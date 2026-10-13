/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include "MLIREngine.h"
#include <math/templatemath.h>
#include <mutex>

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/gpu/OpCategoryTable.h>

#ifdef SD_MLIR_HAS_AFFINE_DIALECT
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#endif
#ifdef SD_MLIR_HAS_AFFINE_PASSES
#include "mlir/Dialect/Affine/Passes.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#ifdef SD_MLIR_HAS_ARMNEON_DIALECT
#include "mlir/Dialect/ArmNeon/ArmNeonDialect.h"
#endif
#ifdef SD_MLIR_HAS_ARMSVE_DIALECT
#include "mlir/Dialect/ArmSVE/IR/ArmSVEDialect.h"
#endif
#ifdef SD_MLIR_HAS_ARMSME_DIALECT
#include "mlir/Dialect/ArmSME/IR/ArmSME.h"
#endif
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#ifdef SD_MLIR_HAS_MATH_DIALECT
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#endif
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

// External interface models. The core dialects only *promise* these interfaces; the
// implementations live in separate libraries and must be attached to the context's
// DialectRegistry. One-shot bufferization (and the analyses/canonicalizations it drives)
// queries BufferizableOpInterface, SubsetOpInterface, ValueBoundsOpInterface and
// AllocationOpInterface on every op it visits; a promised-but-unregistered interface is a
// fatal LLVM error that aborts the process.
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#ifdef SD_MLIR_HAS_AFFINE_DIALECT
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#endif

#ifdef SD_MLIR_HAS_X86VECTOR_DIALECT
#include "mlir/Dialect/X86Vector/X86VectorDialect.h"
#endif
#ifdef SD_MLIR_HAS_AMX_DIALECT
#include "mlir/Dialect/AMX/AMXDialect.h"
#endif
#ifdef SD_MLIR_HAS_AMX_TRANSFORMS
#include "mlir/Dialect/AMX/Transforms.h"
#endif

#ifdef SD_MLIR_HAS_AFFINE_TO_STANDARD
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#endif
#ifdef SD_MLIR_HAS_ARMNEON2D_TO_INTR_PASS
#include "mlir/Conversion/ArmNeon2dToIntr/ArmNeon2dToIntr.h"
#endif
#ifdef SD_MLIR_HAS_ARMSME_TO_LLVM_PASS
#include "mlir/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.h"
#endif
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#ifdef SD_MLIR_HAS_MATH_TO_LLVM_PASS
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#endif
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/TargetParser/Triple.h"

#if LLVM_VERSION_MAJOR >= 22
#define SD_MLIR_CREATE_SCF_TO_CF_PASS() mlir::createSCFToControlFlowPass()
#else
#define SD_MLIR_CREATE_SCF_TO_CF_PASS() mlir::createConvertSCFToCFPass()
#endif
#ifdef SD_MLIR_HAS_VECTOR_TO_LLVM_PASS
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#endif
#ifdef SD_MLIR_HAS_VECTOR_TO_ARMSME_PASS
#include "mlir/Conversion/VectorToArmSME/VectorToArmSME.h"
#endif
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#ifdef SD_MLIR_HAS_X86VECTOR_TRANSLATION
#include "mlir/Target/LLVMIR/Dialect/X86Vector/X86VectorToLLVMIRTranslation.h"
#endif
#ifdef SD_MLIR_HAS_ARMNEON_TRANSLATION
#include "mlir/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.h"
#endif
#ifdef SD_MLIR_HAS_ARMSVE_TRANSLATION
#include "mlir/Target/LLVMIR/Dialect/ArmSVE/ArmSVEToLLVMIRTranslation.h"
#endif
#ifdef SD_MLIR_HAS_ARMSME_TRANSLATION
#include "mlir/Target/LLVMIR/Dialect/ArmSME/ArmSMEToLLVMIRTranslation.h"
#endif
#ifdef SD_MLIR_HAS_AMX_TRANSLATION
#include "mlir/Target/LLVMIR/Dialect/AMX/AMXToLLVMIRTranslation.h"
#endif
#include "mlir/Transforms/Passes.h"

#ifdef MLIR_ENABLE_GPU
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#endif

// SPIR-V / Vulkan support (for ARM mobile GPU targets)
#ifdef SD_MLIR_HAS_SPIRV_DIALECT
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#endif
#ifdef SD_MLIR_HAS_SPIRV_OPS
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#endif
#ifdef SD_MLIR_HAS_SPIRV_PASSES
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#endif
// MLIR 20: GPU-to-SPIRV factory is in GPUToSPIRVPass.h (not GPUToSPIRV.h)
#ifdef SD_MLIR_HAS_GPU_TO_SPIRV_PASS_HEADER
#include "mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h"
#define SD_MLIR_HAS_GPU_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_GPU_TO_SPIRV_LEGACY_HEADER)
#include "mlir/Conversion/GPUToSPIRV/GPUToSPIRV.h"
#define SD_MLIR_HAS_GPU_TO_SPIRV 1
#endif
// LLVM 22's generated conversion API exports this pass in the mlir namespace;
// older packages expose the operation pass through mlir::arith.
#if LLVM_VERSION_MAJOR >= 22
#include "mlir/Conversion/Passes.h"
#define SD_MLIR_CREATE_ARITH_TO_SPIRV_PASS() mlir::createConvertArithToSPIRVPass()
#elif defined(SD_MLIR_HAS_ARITH_TO_SPIRV_HEADER)
#include "mlir/Conversion/ArithToSPIRV/ArithToSPIRV.h"
#define SD_MLIR_CREATE_ARITH_TO_SPIRV_PASS() mlir::arith::createConvertArithToSPIRVPass()
#endif
// MLIR 20: FuncToSPIRV factory moved to FuncToSPIRVPass.h
#ifdef SD_MLIR_HAS_FUNC_TO_SPIRV_PASS_HEADER
#include "mlir/Conversion/FuncToSPIRV/FuncToSPIRVPass.h"
#define SD_MLIR_HAS_FUNC_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_FUNC_TO_SPIRV_LEGACY_HEADER)
#include "mlir/Conversion/FuncToSPIRV/FuncToSPIRV.h"
#define SD_MLIR_HAS_FUNC_TO_SPIRV 1
#endif
// MLIR 20: MemRefToSPIRV factory moved to MemRefToSPIRVPass.h
#ifdef SD_MLIR_HAS_MEMREF_TO_SPIRV_PASS_HEADER
#include "mlir/Conversion/MemRefToSPIRV/MemRefToSPIRVPass.h"
#define SD_MLIR_HAS_MEMREF_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_MEMREF_TO_SPIRV_LEGACY_HEADER)
#include "mlir/Conversion/MemRefToSPIRV/MemRefToSPIRV.h"
#define SD_MLIR_HAS_MEMREF_TO_SPIRV 1
#endif
// MLIR 20: SCFToSPIRV factory moved to SCFToSPIRVPass.h
#ifdef SD_MLIR_HAS_SCF_TO_SPIRV_PASS_HEADER
#include "mlir/Conversion/SCFToSPIRV/SCFToSPIRVPass.h"
#define SD_MLIR_HAS_SCF_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_SCF_TO_SPIRV_LEGACY_HEADER)
#include "mlir/Conversion/SCFToSPIRV/SCFToSPIRV.h"
#define SD_MLIR_HAS_SCF_TO_SPIRV 1
#endif
// MLIR 20: MathToSPIRV factory moved to MathToSPIRVPass.h
#ifdef SD_MLIR_HAS_MATH_TO_SPIRV_PASS_HEADER
#include "mlir/Conversion/MathToSPIRV/MathToSPIRVPass.h"
#define SD_MLIR_HAS_MATH_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_MATH_TO_SPIRV_LEGACY_HEADER)
#include "mlir/Conversion/MathToSPIRV/MathToSPIRV.h"
#define SD_MLIR_HAS_MATH_TO_SPIRV 1
#endif
#ifdef SD_MLIR_HAS_GPU_TO_VULKAN
#include "mlir/Conversion/GPUToVulkan/ConvertGPUToVulkanPass.h"
#endif

// LLVM Target Machine for AOT compilation
#ifdef SD_MLIR_HAS_TARGET_MACHINE
#include "llvm/Target/TargetMachine.h"
#endif
#ifdef SD_MLIR_HAS_TARGET_REGISTRY
#include "llvm/MC/TargetRegistry.h"
#endif
#ifdef SD_MLIR_HAS_LLVMIR_EXPORT
#include "mlir/Target/LLVMIR/Export.h"
#endif
#ifdef SD_MLIR_HAS_LEGACY_PM
#include "llvm/IR/LegacyPassManager.h"
#endif
#ifdef SD_MLIR_HAS_LLVM_FILESYSTEM
#include "llvm/Support/FileSystem.h"
#endif

// Host triple detection for AOT compilation
#ifdef SD_MLIR_HAS_HOST_TARGETPARSER
#include "llvm/TargetParser/Host.h"
#elif defined(SD_MLIR_HAS_HOST_SUPPORT)
#include "llvm/Support/Host.h"
#endif

#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
// The JIT code generator is built here (not by ExecutionEngine::create) so its FP-op fusion can be
// pinned to Strict; see createStrictFusionEngine.
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace sd {
namespace mlir_runtime {

// Static helpers
bool MLIREngine::isArmHost() {
#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64) || defined(_M_ARM)
    return true;
#else
    return false;
#endif
}

std::string MLIREngine::getTargetTriple(AOTTarget target) {
    switch (target) {
        case AOTTarget::HOST:
            return llvm::sys::getDefaultTargetTriple();
        case AOTTarget::AARCH64_LINUX:
            return "aarch64-unknown-linux-gnu";
        case AOTTarget::AARCH64_ANDROID:
            return "aarch64-linux-android";
        case AOTTarget::X86_64_LINUX:
            return "x86_64-unknown-linux-gnu";
        default:
            return llvm::sys::getDefaultTargetTriple();
    }
}

MLIRCompileOptions MLIREngine::getArmAndroidDefaults() {
    MLIRCompileOptions opts;
    opts.aotMode = true;
    opts.aotTarget = AOTTarget::AARCH64_ANDROID;
    opts.enableArmNeon = true;
    opts.enableArmSVE = false;   // Most Android devices don't have SVE
    opts.enableArmSME = false;   // SME not available on mobile
    opts.enableX86Vector = false;
    opts.enableAMX = false;
    opts.armTileSize = 16;       // ARM L1 cache friendly
    opts.armVectorWidth = 128;   // NEON is 128-bit fixed
    opts.armDotProduct = true;   // Most modern ARM SoCs support this
    opts.optLevel = 2;
    opts.tileSize = 16;
    return opts;
}

namespace {
// Legacy wrapper for backward compatibility in pipeline code
bool isArmHostCompilationTarget() {
    return MLIREngine::isArmHost();
}

// The host JIT target machine with FP-op fusion pinned to Strict: the code generator never fuses an
// fmul/fadd pair (nor an llvm.fmuladd) into a fused multiply-add, whatever the target's default
// (AArch64 and x86 FMA hosts would otherwise be free to contract under Fast). The only fused
// multiply-adds in a kernel are therefore the explicit math.fma / llvm.fma ops an IR builder emits
// -- CpuIRBuilder emits them exactly where the eager build contracts (see its FMA notes) -- and no
// arith op ever carries the `contract` fast-math flag. detectHost keeps the host CPU name and
// features, exactly as ExecutionEngine::create does when it builds the machine itself.
llvm::Expected<std::unique_ptr<llvm::TargetMachine>> createStrictFusionJitTargetMachine() {
    auto builder = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!builder) {
        return builder.takeError();
    }
    builder->getOptions().AllowFPOpFusion = llvm::FPOpFusion::Strict;
    builder->setCodeGenOptLevel(llvm::CodeGenOptLevel::Default);
    return builder->createTargetMachine();
}

// ExecutionEngine::create over the lowered module, generating code with the strict-fusion target
// machine above. A failure is reported with its cause and yields null -- never an engine built on a
// default (non-strict) target machine.
std::unique_ptr<mlir::ExecutionEngine> createStrictFusionEngine(mlir::ModuleOp module, int optLevel) {
    auto targetMachine = createStrictFusionJitTargetMachine();
    if (!targetMachine) {
        llvm::errs() << "MLIREngine: cannot create the strict FP-fusion JIT target machine: "
                     << llvm::toString(targetMachine.takeError()) << "\n";
        return nullptr;
    }

    mlir::ExecutionEngineOptions engineOptions;
    // Use the same host cost model for optimization and code generation. The engine owns this
    // target machine while the transformer runs; its strict FP-fusion policy is unchanged.
    engineOptions.transformer = mlir::makeOptimizingTransformer(
        static_cast<unsigned>(optLevel), /*sizeLevel=*/0, targetMachine->get());
    engineOptions.jitCodeGenOptLevel = llvm::CodeGenOptLevel::Default;

    auto maybeEngine = mlir::ExecutionEngine::create(module, engineOptions, std::move(*targetMachine));
    if (!maybeEngine) {
        llvm::errs() << "MLIREngine: JIT execution engine creation failed: "
                     << llvm::toString(maybeEngine.takeError()) << "\n";
        return nullptr;
    }
    return std::move(*maybeEngine);
}

// The JIT materializes code lazily, at the first lookup. Resolving the packed entry point here makes
// a kernel that cannot be materialized (an unresolved external symbol, a codegen failure) a compile
// failure -- cached as such, and declined by the platform CHECKs that precompile -- instead of an
// error at the first dispatch of an op the helper already accepted.
std::shared_ptr<CompiledKernel> createLinkedKernel(std::unique_ptr<mlir::ExecutionEngine> engine,
                                                   const std::string& entryPoint) {
    if (!engine) {
        return nullptr;
    }
    auto packed = engine->lookupPacked(entryPoint);
    if (!packed) {
        llvm::errs() << "MLIREngine: cannot materialize '" << entryPoint
                     << "': " << llvm::toString(packed.takeError()) << "\n";
        return nullptr;
    }
    return std::make_shared<CompiledKernel>(std::move(engine), entryPoint);
}

// f32 <-> bf16 extf/truncf -> integer bit operations only. ArithExpandOpsPass is not used: it also
// rewrites maximumf/minimumf/maxnumf/minnumf and the ceil/floor divisions, which the lowering
// already maps to LLVM intrinsics with the semantics the kernels were validated against.
class ExpandBFloat16ConversionsPass final
    : public mlir::PassWrapper<ExpandBFloat16ConversionsPass, mlir::OperationPass<mlir::ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandBFloat16ConversionsPass)

    void getDependentDialects(mlir::DialectRegistry& registry) const override {
        registry.insert<mlir::arith::ArithDialect>();
    }

    void runOnOperation() override {
        mlir::RewritePatternSet patterns(&getContext());
        mlir::arith::populateExpandBFloat16Patterns(patterns);
        if (mlir::failed(mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
            signalPassFailure();
        }
    }
};

// Hosts without bf16 instructions (x86 before AVX512-BF16, AArch64 before FEAT_BF16) make LLVM
// legalize bf16 arithmetic by promoting to f32 and rounding back through the __truncsfbf2 libcall,
// which only libgcc >= 13 / compiler-rt export: on older toolchains the JIT could not resolve it, so
// every BFLOAT16 kernel failed at its first dispatch. Instead, bf16 math and arith ops become f32
// ops between explicit roundings (each bf16 operation is one f32 operation rounded once, as in
// bfloat16's operators), and those roundings become the integer round-to-nearest-even sequence with
// NaN -> 0x7FC0 -- the same algorithm as bfloat16::operator=(float). f16 keeps its existing lowering.
// The Vulkan pipeline applies the same three steps before its bf16 storage legalization.
void addBFloat16SoftwareLowering(mlir::PassManager& pm) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
    mlir::math::MathExtendToSupportedTypesOptions mathOptions;
    mathOptions.extraTypeStrs.push_back("f16");
    pm.addPass(mlir::math::createMathExtendToSupportedTypes(mathOptions));
#endif
    mlir::arith::ArithEmulateUnsupportedFloatsOptions emulateOptions;
    emulateOptions.sourceTypeStrs.push_back("bf16");
    emulateOptions.targetTypeStr = "f32";
    pm.addPass(mlir::arith::createArithEmulateUnsupportedFloats(emulateOptions));
    pm.addPass(std::make_unique<ExpandBFloat16ConversionsPass>());
}

// Every dialect the CPU/ARM/Vulkan lowering pipelines load, plus the external interface models
// those dialects promise. Upstream ships these models outside the dialect libraries, so a
// context that loads arith/tensor/linalg/scf/vector/memref/func/cf without them aborts the
// first time one-shot bufferization (or a value-bounds/subset query) touches one of their ops.
void registerLoweringPipelineDialectsAndExtensions(mlir::DialectRegistry& registry) {
    registry.insert<mlir::arith::ArithDialect,
                    mlir::bufferization::BufferizationDialect,
                    mlir::cf::ControlFlowDialect,
                    mlir::func::FuncDialect,
                    mlir::linalg::LinalgDialect,
                    mlir::LLVM::LLVMDialect,
                    mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect,
                    mlir::tensor::TensorDialect,
                    mlir::vector::VectorDialect>();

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

    // SubsetOpInterface / SubsetInsertionOpInterface (one-shot analysis of insert/extract slices).
    mlir::linalg::registerSubsetOpInterfaceExternalModels(registry);
    mlir::tensor::registerSubsetOpInterfaceExternalModels(registry);
    mlir::vector::registerSubsetOpInterfaceExternalModels(registry);

    // ValueBoundsOpInterface (bufferization/canonicalization bound queries).
    mlir::arith::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::linalg::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::memref::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::scf::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::tensor::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::vector::registerValueBoundsOpInterfaceExternalModels(registry);
#ifdef SD_MLIR_HAS_AFFINE_DIALECT
    mlir::affine::registerValueBoundsOpInterfaceExternalModels(registry);
#endif

#ifdef SD_MLIR_HAS_AMX_TRANSFORMS
    // AMX conversion interface so generic LLVM conversion can lower AMX ops.
    mlir::registerConvertAMXToLLVMInterface(registry);
#endif
}
}  // namespace

//===----------------------------------------------------------------------===//
// CompiledKernel Implementation
//===----------------------------------------------------------------------===//

CompiledKernel::CompiledKernel(std::unique_ptr<mlir::ExecutionEngine> engine,
                               const std::string& entryPoint)
    : _engine(std::move(engine)), _entryPoint(entryPoint) {}

CompiledKernel::~CompiledKernel() = default;

CompiledKernel::CompiledKernel(CompiledKernel&& other) noexcept
    : _engine(std::move(other._engine)), _entryPoint(std::move(other._entryPoint)) {}

CompiledKernel& CompiledKernel::operator=(CompiledKernel&& other) noexcept {
    if (this != &other) {
        _engine = std::move(other._engine);
        _entryPoint = std::move(other._entryPoint);
    }
    return *this;
}

namespace {
// The whole addressed storage interval, including negative strides. buffer() already points at
// the view's logical origin. CpuIRBuilder biases every index by -minimum, and the descriptor base
// is shifted by minimum (not by NDArray::offset() again). This keeps memref indices nonnegative.
bool addressedElementSpan(NDArray* arr, int64_t& minimum, int64_t& span) {
    minimum = 0;
    span = 0;
    if (arr->lengthOf() <= 0) return true;
    const int rank = arr->rankOf();
    const sd::LongType* shape = arr->shapeOf();
    const sd::LongType* strides = arr->stridesOf();
    int64_t maxOffset = 0;
    const int64_t limit = std::numeric_limits<int64_t>::max();
    for (int d = 0; d < rank; d++) {
        if (shape[d] <= 0 || strides[d] == std::numeric_limits<int64_t>::min()) return false;
        const int64_t magnitude = strides[d] < 0 ? -strides[d] : strides[d];
        if (magnitude && shape[d] - 1 > limit / magnitude) return false;
        const int64_t reach = (shape[d] - 1) * magnitude;
        if (strides[d] < 0) {
            if (reach > limit + minimum) return false;
            minimum -= reach;
        } else {
            if (reach > limit - maxOffset) return false;
            maxOffset += reach;
        }
    }
    if (maxOffset > limit + minimum - 1 || arr->offset() < -minimum) return false;
    span = maxOffset - minimum + 1;
    return true;
}
}  // namespace

// sd::DataType (as static_cast<int>) -> MLIR element type of its storage. BOOL is one byte per
// element (i8, 0/1). A null type means "no lowering for this dtype"; callers fail compilation.
static mlir::Type mlirElementTypeFor(mlir::MLIRContext* ctx, int dtype) {
    switch (static_cast<sd::DataType>(dtype)) {
        case sd::DataType::HALF:     return mlir::Float16Type::get(ctx);
        case sd::DataType::BFLOAT16: return mlir::BFloat16Type::get(ctx);
        case sd::DataType::FLOAT32:  return mlir::Float32Type::get(ctx);
        case sd::DataType::DOUBLE:   return mlir::Float64Type::get(ctx);
        case sd::DataType::INT32:    return mlir::IntegerType::get(ctx, 32);
        case sd::DataType::INT64:    return mlir::IntegerType::get(ctx, 64);
        case sd::DataType::BOOL:     return mlir::IntegerType::get(ctx, 8);
        default:                     return mlir::Type();
    }
}

bool CompiledKernel::execute(const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs) {
    if (!isValid()) {
        return false;
    }

    // Pack NDArray buffers into MLIR's invokePacked format.
    // For each rank-1 memref arg, invokePacked expects 5 void* entries:
    //   &basePtr, &alignedPtr, &offset, &sizes[0], &strides[0]
    // Then one entry for the index (n_elements) arg at the end.
    // Every array is bound as a flat memref over its addressed storage: base = buffer() + minimum
    // relative offset, memref offset 0, unit memref stride, and size = maximum - minimum + 1. The array's
    // logical layout (extents, element strides, order) is compiled into the kernel, whose loads and
    // stores compute each element's offset from it; the caller keys kernels by that layout.

    int numBufferArgs = static_cast<int>(inputs.size() + outputs.size());
    int numPackedEntries = numBufferArgs * 5 + 1;  // 5 per memref + 1 for n_elements

    // Allocate descriptor storage for all memref args
    struct MemRefDescriptor {
        void* basePtr;
        void* alignedPtr;
        int64_t offset;
        int64_t sizes[1];
        int64_t strides[1];
    };

    std::vector<MemRefDescriptor> descriptors(numBufferArgs);
    std::vector<void*> packedArgs(numPackedEntries);

    // Determine n_elements from the first input
    int64_t nElements = 0;
    if (!inputs.empty() && inputs[0]) {
        nElements = inputs[0]->lengthOf();
    } else if (!outputs.empty() && outputs[0]) {
        nElements = outputs[0]->lengthOf();
    }

    int packedIdx = 0;
    int descIdx = 0;

    // Pack input buffers
    for (auto* arr : inputs) {
        if (!arr) return false;
        auto& desc = descriptors[descIdx];
        int64_t minimum = 0, span = 0;
        if (!addressedElementSpan(arr, minimum, span)) return false;
        const auto elementBytes = DataTypeUtils::sizeOfElement(arr->dataType());
        desc.basePtr = static_cast<int8_t*>(arr->buffer()) + minimum * elementBytes;
        desc.alignedPtr = desc.basePtr;
        desc.offset = 0;
        desc.sizes[0] = span;
        desc.strides[0] = 1;

        packedArgs[packedIdx++] = &desc.basePtr;
        packedArgs[packedIdx++] = &desc.alignedPtr;
        packedArgs[packedIdx++] = &desc.offset;
        packedArgs[packedIdx++] = &desc.sizes[0];
        packedArgs[packedIdx++] = &desc.strides[0];
        descIdx++;
    }

    // Pack output buffers
    for (auto* arr : outputs) {
        if (!arr) return false;
        auto& desc = descriptors[descIdx];
        int64_t minimum = 0, span = 0;
        if (!addressedElementSpan(arr, minimum, span)) return false;
        const auto elementBytes = DataTypeUtils::sizeOfElement(arr->dataType());
        desc.basePtr = static_cast<int8_t*>(arr->buffer()) + minimum * elementBytes;
        desc.alignedPtr = desc.basePtr;
        desc.offset = 0;
        desc.sizes[0] = span;
        desc.strides[0] = 1;

        packedArgs[packedIdx++] = &desc.basePtr;
        packedArgs[packedIdx++] = &desc.alignedPtr;
        packedArgs[packedIdx++] = &desc.offset;
        packedArgs[packedIdx++] = &desc.sizes[0];
        packedArgs[packedIdx++] = &desc.strides[0];
        descIdx++;
    }

    // Pack n_elements as index type (int64_t)
    packedArgs[packedIdx++] = &nElements;

    // Invoke the JIT-compiled function
    // An llvm::Error must be consumed: streaming it does not mark it checked, and an unchecked
    // Error aborts the process when destroyed (a failed BFLOAT16 dispatch killed the JVM this way).
    auto error = _engine->invokePacked(_entryPoint, packedArgs);
    if (error) {
        llvm::errs() << "CpuIRBuilder: JIT execution failed: " << llvm::toString(std::move(error)) << "\n";
        return false;
    }

    return true;
}

//===----------------------------------------------------------------------===//
// MLIREngine Implementation
//===----------------------------------------------------------------------===//

MLIREngine& MLIREngine::getInstance() {
    static MLIREngine* instance = nullptr;
    static std::once_flag initFlag;
    std::call_once(initFlag, []() {
        instance = new MLIREngine();
    });
    return *instance;
}

MLIREngine::MLIREngine() {
    // Initialize LLVM targets — both native (for JIT) and all targets (for AOT cross-compilation)
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    // Initialize cross-compilation targets for AOT mode
    llvm::InitializeAllTargets();
    llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
    llvm::InitializeAllAsmParsers();
}

MLIREngine::~MLIREngine() = default;

bool MLIREngine::initialize() {
    if (_initialized) {
        return true;
    }

    // Create the MLIR context over a registry that already carries every external interface
    // model the lowering pipelines query, so the models are attached before any dialect loads.
    mlir::DialectRegistry registry;
    registerLoweringPipelineDialectsAndExtensions(registry);
    _context = std::make_unique<mlir::MLIRContext>(registry);

    // Load required dialects
    _context->loadDialect<mlir::arith::ArithDialect>();
    _context->loadDialect<mlir::cf::ControlFlowDialect>();
    _context->loadDialect<mlir::func::FuncDialect>();
    _context->loadDialect<mlir::linalg::LinalgDialect>();
    _context->loadDialect<mlir::memref::MemRefDialect>();
    _context->loadDialect<mlir::scf::SCFDialect>();
    _context->loadDialect<mlir::tensor::TensorDialect>();
    _context->loadDialect<mlir::vector::VectorDialect>();
    _context->loadDialect<mlir::LLVM::LLVMDialect>();
#ifdef SD_MLIR_HAS_MATH_DIALECT
    _context->loadDialect<mlir::math::MathDialect>();
#endif
    _context->loadDialect<mlir::bufferization::BufferizationDialect>();
#ifdef SD_MLIR_HAS_AFFINE_DIALECT
    _context->loadDialect<mlir::affine::AffineDialect>();
#endif
#ifdef SD_MLIR_HAS_X86VECTOR_DIALECT
    _context->loadDialect<mlir::x86vector::X86VectorDialect>();
#endif
#ifdef SD_MLIR_HAS_AMX_DIALECT
    _context->loadDialect<mlir::amx::AMXDialect>();
#endif
#ifdef SD_MLIR_HAS_ARMNEON_DIALECT
    _context->loadDialect<mlir::arm_neon::ArmNeonDialect>();
#endif
#ifdef SD_MLIR_HAS_ARMSVE_DIALECT
    _context->loadDialect<mlir::arm_sve::ArmSVEDialect>();
#endif
#ifdef SD_MLIR_HAS_ARMSME_DIALECT
    _context->loadDialect<mlir::arm_sme::ArmSMEDialect>();
#endif

#ifdef MLIR_ENABLE_GPU
    _context->loadDialect<mlir::gpu::GPUDialect>();
#endif

#ifdef SD_MLIR_HAS_SPIRV_DIALECT
    _context->loadDialect<mlir::spirv::SPIRVDialect>();
#endif

    // translateModuleToLLVMIR walks the builtin.module itself through the dialect-translation
    // interface, so the builtin dialect needs its translation registered alongside llvm's.
    mlir::registerBuiltinDialectTranslation(*_context);
    mlir::registerLLVMDialectTranslation(*_context);
#ifdef SD_MLIR_HAS_X86VECTOR_TRANSLATION
    mlir::registerX86VectorDialectTranslation(*_context);
#endif
#ifdef SD_MLIR_HAS_ARMNEON_TRANSLATION
    mlir::registerArmNeonDialectTranslation(*_context);
#endif
#ifdef SD_MLIR_HAS_ARMSVE_TRANSLATION
    mlir::registerArmSVEDialectTranslation(*_context);
#endif
#ifdef SD_MLIR_HAS_ARMSME_TRANSLATION
    mlir::registerArmSMEDialectTranslation(*_context);
#endif
#ifdef SD_MLIR_HAS_AMX_TRANSLATION
    mlir::registerAMXDialectTranslation(*_context);
#endif

    _initialized = true;
    return true;
}

namespace {

// Vulkan/SPIR-V cannot meet native sd_expm1 / sd_log1p / sd_tanh (templatemath.h), so these ops are
// declined there. MathToSPIRV lowers math.exp / math.log / math.powf to GLSL.std.450 Exp / Log / Pow,
// and Vulkan leaves their precision to the implementation. Exp may be off by 3 + 2|x| ULP. Log has
// only an ABSOLUTE error bound of 2^-21 on [0.5, 2]. Pow is inherited from exp2(y * log2(x)).
// - Kahan's expm1/log1p forms (sdExpm1 / sdLog1p in createModuleForOp) are only as accurate as the
//   exp/log beneath them, and they evaluate log(u) exactly where Log's bound is absolute (u near 1).
// - sd_tanh is native's powf formula (sdTanh), which GLSL Pow cannot reproduce.
// - GELU's sd_sigmoid, and the sd_tanh in mish, rest on the same GLSL Exp / Pow.
// MLIREngine has no non-GLSL exp/log/pow for SPIR-V, so on Vulkan these ops would quietly differ from
// the native results. They are declined; the CPU (MathToLLVM) pipelines keep them, lowered through
// llvm.exp / llvm.log / llvm.pow, the libm calls native makes.
//
// This set names every unary lowering in createModuleForOp built on sdExpm1 / sdLog1p / sdTanh, plus
// gelu:
// - expm1, elu, selu (via sd_expm1);
// - log1p, softplus (via sd_log1p);
// - mish (via sd_log1p and sd_tanh);
// - tanh (via sd_tanh);
// - gelu (via sd_sigmoid).
// Add to it whenever a lowering starts using one of these helpers.
bool spirvCannotMatchNative(const std::string& opName) {
    std::string op = opName;
    std::transform(op.begin(), op.end(), op.begin(), [](unsigned char c) { return std::tolower(c); });
    return op == "expm1" || op == "log1p" || op == "elu" || op == "selu" || op == "softplus" ||
           op == "mish" || op == "tanh" || op == "gelu";
}

// Modules that callers build themselves (compileModule) can contain math.expm1,
// math.log1p or math.tanh. MathToSPIRV rewrites expm1 and log1p to exp(x) - 1 and log(1 + x), which
// cancel near 0 (expm1(1e-10) -> 0), on top of the GLSL Exp/Log precision gap. It maps math.tanh to
// GLSL Tanh, whose precision Vulkan leaves to the implementation and which is not sd_tanh's
// formula. Such modules are declined on Vulkan.
bool moduleHasInexactSpirvMath(mlir::ModuleOp module) {
#ifdef SD_MLIR_HAS_MATH_DIALECT
    bool found = false;
    module.walk([&](mlir::Operation* op) {
        if (mlir::isa<mlir::math::ExpM1Op, mlir::math::Log1pOp, mlir::math::TanhOp>(op)) {
            found = true;
            return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
    });
    return found;
#else
    (void)module;
    return false;
#endif
}

// Categories that createModuleForOp lowers to one flat scf.for over the runtime n_elements argument.
// Platform admission binds only dense operands laid out like the output (mlirDenseSameLayout), so
// flat index i is the same logical element everywhere and the operand extents never enter the code.
bool isFlatElementwiseCategory(sd::graph::TritonOpCategory category) {
    switch (category) {
        case sd::graph::TritonOpCategory::UNARY_ELEMENTWISE:
        case sd::graph::TritonOpCategory::BINARY_ELEMENTWISE:
        case sd::graph::TritonOpCategory::COMPARISON:
        case sd::graph::TritonOpCategory::IDENTITY:
        case sd::graph::TritonOpCategory::CAST:
        case sd::graph::TritonOpCategory::TERNARY:
            return true;
        default:
            return false;
    }
}

// Typing and keying flat elementwise kernels by shape JIT-compiled a fresh module (~10 ms) for every
// new length and added an entry per length to the unbounded kernel cache, e.g. once per decode step
// as a sequence dimension grows. On the CPU JIT they are compiled once per (op, dtypes, options) over
// dynamically sized memrefs instead. SPIR-V/GPU pipelines keep static extents.
bool lengthAgnosticCpuKernel(const std::string& opName, const MLIRCompileOptions& options) {
    if (options.enableVulkan || options.enableGPU) return false;
    const auto& table = sd::graph::getOpCategoryTable();
    auto it = table.find(opName);
    return it != table.end() && isFlatElementwiseCategory(it->second);
}

std::vector<std::vector<int64_t>> dynamicFlatShapes(size_t operandCount) {
    return std::vector<std::vector<int64_t>>(operandCount, std::vector<int64_t>{mlir::ShapedType::kDynamic});
}

}  // namespace

std::shared_ptr<CompiledKernel> MLIREngine::compile(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MLIRCompileOptions& options) {

    if (!_initialized && !initialize()) {
        return nullptr;
    }

    if (options.enableVulkan && spirvCannotMatchNative(opName)) {
        llvm::errs() << "MLIREngine::compile: declining '" << opName
                     << "' on Vulkan/SPIR-V: GLSL Exp/Log/Pow precision cannot meet sd_expm1/sd_log1p/sd_tanh/sd_sigmoid\n";
        return nullptr;
    }

    // Create MLIR module for the operation
    auto module = createModuleForOp(
        opName, lengthAgnosticCpuKernel(opName, options) ? dynamicFlatShapes(inputShapes.size()) : inputShapes,
        inputTypes);
    if (!module) {
        return nullptr;
    }

    // Build lowering pipeline
    mlir::PassManager pm(_context.get());

    if (options.enableVulkan) {
        buildVulkanPipeline(pm, options);
    } else if (options.enableGPU) {
        buildGPUPipeline(pm, options);
    } else if (isArmHost() || options.aotTarget == AOTTarget::AARCH64_LINUX ||
               options.aotTarget == AOTTarget::AARCH64_ANDROID) {
        buildARMCPUPipeline(pm, options);
    } else {
        buildCPUPipeline(pm, options);
    }

    // Run the lowering pipeline
    if (mlir::failed(pm.run(*module))) {
        return nullptr;
    }

#ifdef MLIR_DEBUG_DUMPS
    if (options.debugDumps) {
        module->dump();
    }
#endif

    // Execution engine on the strict FP-fusion JIT target machine.
    return createLinkedKernel(createStrictFusionEngine(*module, options.optLevel), opName + "_kernel");
}

std::shared_ptr<CompiledKernel> MLIREngine::compile(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MlirOpParams& params,
    const MLIRCompileOptions& options) {

    if (!_initialized && !initialize()) {
        return nullptr;
    }

    if (options.enableVulkan && spirvCannotMatchNative(opName)) {
        llvm::errs() << "MLIREngine::compile(params): declining '" << opName
                     << "' on Vulkan/SPIR-V: GLSL Exp/Log/Pow precision cannot meet sd_expm1/sd_log1p/sd_tanh/sd_sigmoid\n";
        return nullptr;
    }

    // Create MLIR module with extended params
    auto module = createModuleForOp(opName, inputShapes, inputTypes, params);
    if (!module) {
        return nullptr;
    }

    // Build lowering pipeline
    mlir::PassManager pm(_context.get());

    if (options.enableVulkan) {
        buildVulkanPipeline(pm, options);
    } else if (options.enableGPU) {
        buildGPUPipeline(pm, options);
    } else if (isArmHost() || options.aotTarget == AOTTarget::AARCH64_LINUX ||
               options.aotTarget == AOTTarget::AARCH64_ANDROID) {
        buildARMCPUPipeline(pm, options);
    } else {
        buildCPUPipeline(pm, options);
    }

    if (mlir::failed(pm.run(*module))) {
        return nullptr;
    }

    // Execution engine on the strict FP-fusion JIT target machine.
    return createLinkedKernel(createStrictFusionEngine(*module, options.optLevel), opName + "_kernel");
}

std::shared_ptr<CompiledKernel> MLIREngine::compileModule(
    mlir::OwningOpRef<mlir::ModuleOp> module,
    const std::string& entryPoint,
    const MLIRCompileOptions& options) {

    if (!_initialized && !initialize()) {
        return nullptr;
    }

    if (!module) {
        return nullptr;
    }

    if (options.enableVulkan && moduleHasInexactSpirvMath(*module)) {
        llvm::errs() << "MLIREngine::compileModule: declining '" << entryPoint
                     << "' on Vulkan/SPIR-V: math.expm1/math.log1p/math.tanh have no accurate SPIR-V lowering\n";
        return nullptr;
    }

    // Build lowering pipeline — select ARM pipeline when on ARM host
    mlir::PassManager pm(_context.get());

    if (options.enableVulkan) {
        buildVulkanPipeline(pm, options);
    } else if (isArmHost() || options.aotTarget == AOTTarget::AARCH64_LINUX ||
               options.aotTarget == AOTTarget::AARCH64_ANDROID) {
        buildARMCPUPipeline(pm, options);
    } else {
        buildCPUPipeline(pm, options);
    }

    // Run the lowering pipeline
    if (mlir::failed(pm.run(*module))) {
        return nullptr;
    }

    if (options.debugDumps) {
        module->dump();
    }

    // Execution engine on the strict FP-fusion JIT target machine.
    return createLinkedKernel(createStrictFusionEngine(*module, options.optLevel), entryPoint);
}

std::shared_ptr<CompiledKernel> MLIREngine::getOrCompile(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MLIRCompileOptions& options) {

    if (!_cachingEnabled) {
        return compile(opName, inputShapes, inputTypes, options);
    }

    // Length-agnostic kernels share one entry across all operand lengths (see lengthAgnosticCpuKernel).
    std::string cacheKey = generateCacheKey(
        opName, lengthAgnosticCpuKernel(opName, options) ? dynamicFlatShapes(inputShapes.size()) : inputShapes,
        inputTypes, options);

    {
        std::lock_guard<std::mutex> lock(_cacheMutex);
        auto it = _cache.find(cacheKey);
        if (it != _cache.end()) {
            ++_cacheHits;
            return it->second;
        }
        ++_cacheMisses;
    }

    // Compile outside the lock
    auto kernel = compile(opName, inputShapes, inputTypes, options);

    // Cache failures too (null entry): a lowering failure is a deterministic function of the key,
    // and platform CHECKs precompile, so an uncached failure re-ran the whole MLIR pipeline on
    // every dispatch of a shape the helper can never take.
    {
        std::lock_guard<std::mutex> lock(_cacheMutex);
        _cache[cacheKey] = kernel;
    }

    return kernel;
}

std::shared_ptr<CompiledKernel> MLIREngine::getOrCompile(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MlirOpParams& params,
    const MLIRCompileOptions& options) {

    if (!_cachingEnabled) {
        return compile(opName, inputShapes, inputTypes, params, options);
    }

    // Include params in cache key for uniqueness
    std::string cacheKey = generateCacheKey(opName, inputShapes, inputTypes, options);
    std::ostringstream extra;
    extra << "_out" << params.numOutputs;
    for (auto& os : params.outputShapes) {
        for (auto d : os) extra << d << "x";
        extra << "_";
    }
    for (auto ia : params.iArgs) extra << ia << ",";
    // Lowerings bake tArgs (fill value, range start/step) and bArgs into the module, so they
    // are part of the kernel identity; hexfloat keeps distinct doubles distinct.
    extra << "_t";
    for (auto ta : params.tArgs) extra << std::hexfloat << ta << std::defaultfloat << ",";
    extra << "_b";
    for (auto ba : params.bArgs) extra << (ba ? 1 : 0) << ",";
    cacheKey += extra.str();

    {
        std::lock_guard<std::mutex> lock(_cacheMutex);
        auto it = _cache.find(cacheKey);
        if (it != _cache.end()) {
            ++_cacheHits;
            return it->second;
        }
        ++_cacheMisses;
    }

    auto kernel = compile(opName, inputShapes, inputTypes, params, options);

    // Failures are cached as null entries (see the overload above).
    {
        std::lock_guard<std::mutex> lock(_cacheMutex);
        _cache[cacheKey] = kernel;
    }

    return kernel;
}

void MLIREngine::clearCache() {
    std::lock_guard<std::mutex> lock(_cacheMutex);
    _cache.clear();
    _cacheHits = 0;
    _cacheMisses = 0;
}

size_t MLIREngine::getCacheSize() const {
    std::lock_guard<std::mutex> lock(_cacheMutex);
    return _cache.size();
}

void MLIREngine::setDefaultOptions(const MLIRCompileOptions& options) {
    _defaultOptions = options;
}

void MLIREngine::buildCPUPipeline(mlir::PassManager& pm,
                                  const MLIRCompileOptions& options) {
    // Canonicalization and CSE
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // Linalg optimizations
    if (options.enableOptimizations) {
#ifdef SD_MLIR_HAS_AFFINE_PASSES
        if (options.enableAffineOptimizations) {
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createSimplifyAffineStructuresPass());
            pm.addPass(mlir::affine::createLoopFusionPass());
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createAffineLoopNormalizePass());
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createAffineLoopInvariantCodeMotionPass());
        }
#endif
    }

    // Bufferization (tensor -> memref)
    pm.addPass(mlir::bufferization::createOneShotBufferizePass());

    // Remaining linalg ops become scf loops while the module is still structured. The former
    // LinalgToStandard step here (substituted for the removed LinalgToLLVM) ran after SCF->CF; it
    // is a full conversion without cf as a legal dialect, so every kernel with a loop failed with
    // "failed to legalize operation 'cf.br'" and no MLIR CPU kernel ever compiled.
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());

#ifdef SD_MLIR_HAS_AFFINE_TO_STANDARD
    if (options.enableAffineOptimizations) {
        pm.addPass(mlir::createLowerAffinePass());
    }
#endif

    addBFloat16SoftwareLowering(pm);

    // Lower to LLVM
    pm.addPass(SD_MLIR_CREATE_SCF_TO_CF_PASS());
#ifdef SD_MLIR_HAS_ARMNEON2D_TO_INTR_PASS
    if (options.enableVectorization && options.enableArmNeon && isArmHostCompilationTarget()) {
        pm.addPass(mlir::createConvertArmNeon2dToIntrPass());
    }
#endif
#if defined(SD_MLIR_HAS_VECTOR_TO_ARMSME_PASS) && defined(SD_MLIR_HAS_ARMSME_TO_LLVM_PASS)
    if (options.enableVectorization && options.enableArmSME && isArmHostCompilationTarget()) {
        pm.addPass(mlir::createConvertVectorToArmSMEPass());
        pm.addPass(mlir::createConvertArmSMEToLLVMPass(/*dumpTileLiveRanges=*/false));
    }
#endif
#ifdef SD_MLIR_HAS_VECTOR_TO_LLVM_PASS
    if (options.enableVectorization && options.enableX86Vector) {
        pm.addPass(mlir::createConvertVectorToLLVMPass());
    }
#endif
    pm.addPass(mlir::createConvertFuncToLLVMPass());
    pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
    pm.addPass(mlir::createConvertControlFlowToLLVMPass());
    pm.addPass(mlir::createArithToLLVMConversionPass());
#ifdef SD_MLIR_HAS_MATH_TO_LLVM_PASS
    pm.addPass(mlir::createConvertMathToLLVMPass());
#endif

    // Final cleanup
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
}

void MLIREngine::buildARMCPUPipeline(mlir::PassManager& pm,
                                     const MLIRCompileOptions& options) {
    // ARM-specific CPU lowering pipeline with tuned tiling and vectorization.
    // ARM L1 caches are typically 32-64KB (vs 32-48KB on x86), but NEON is
    // only 128-bit (vs 256-512 on x86), so we use smaller tiles and narrower vectors.

    // Canonicalization and CSE
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // Linalg optimizations with ARM-tuned tiling
    if (options.enableOptimizations) {
#ifdef SD_MLIR_HAS_AFFINE_PASSES
        if (options.enableAffineOptimizations) {
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createSimplifyAffineStructuresPass());
            pm.addPass(mlir::affine::createLoopFusionPass());
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createAffineLoopNormalizePass());
            pm.addNestedPass<mlir::func::FuncOp>(
                mlir::affine::createAffineLoopInvariantCodeMotionPass());
        }
#endif
    }

    // Bufferization (tensor -> memref)
    pm.addPass(mlir::bufferization::createOneShotBufferizePass());

    // Remaining linalg ops become scf loops before SCF->CF (see buildCPUPipeline).
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());

#ifdef SD_MLIR_HAS_AFFINE_TO_STANDARD
    if (options.enableAffineOptimizations) {
        pm.addPass(mlir::createLowerAffinePass());
    }
#endif

    addBFloat16SoftwareLowering(pm);

    // Lower to LLVM with ARM-specific passes
    pm.addPass(SD_MLIR_CREATE_SCF_TO_CF_PASS());

    // ARM NEON: Convert 2D operations to NEON intrinsics
#ifdef SD_MLIR_HAS_ARMNEON2D_TO_INTR_PASS
    if (options.enableVectorization && options.enableArmNeon) {
        pm.addPass(mlir::createConvertArmNeon2dToIntrPass());
    }
#endif

    // ARM SME: Scalable matrix extension lowering (for large matmul on ARM)
#if defined(SD_MLIR_HAS_VECTOR_TO_ARMSME_PASS) && defined(SD_MLIR_HAS_ARMSME_TO_LLVM_PASS)
    if (options.enableVectorization && options.enableArmSME) {
        pm.addPass(mlir::createConvertVectorToArmSMEPass());
        pm.addPass(mlir::createConvertArmSMEToLLVMPass(/*dumpTileLiveRanges=*/false));
    }
#endif

    // Vector lowering — ARM doesn't use x86 vector, use generic vector→LLVM
#ifdef SD_MLIR_HAS_VECTOR_TO_LLVM_PASS
    if (options.enableVectorization) {
        pm.addPass(mlir::createConvertVectorToLLVMPass());
    }
#endif

    pm.addPass(mlir::createConvertFuncToLLVMPass());
    pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
    pm.addPass(mlir::createConvertControlFlowToLLVMPass());
    pm.addPass(mlir::createArithToLLVMConversionPass());
#ifdef SD_MLIR_HAS_MATH_TO_LLVM_PASS
    pm.addPass(mlir::createConvertMathToLLVMPass());
#endif

    // Final cleanup
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
}

void MLIREngine::buildGPUPipeline(mlir::PassManager& pm,
                                  const MLIRCompileOptions& options) {
#ifdef MLIR_ENABLE_GPU
    // Similar to CPU but with GPU-specific passes
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // Lower to NVVM
    pm.addPass(mlir::createConvertGPUToNVVMPass());

    // Final cleanup
    pm.addPass(mlir::createCanonicalizerPass());
#else
    // Fall back to CPU pipeline if GPU not enabled
    buildCPUPipeline(pm, options);
#endif
}

void MLIREngine::buildVulkanPipeline(mlir::PassManager& pm,
                                     const MLIRCompileOptions& options) {
    // Vulkan/SPIR-V pipeline for ARM mobile GPUs (Mali, Adreno).
    // Lowers gpu dialect → SPIR-V → Vulkan runtime calls.

    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());

    // Bufferization first
    pm.addPass(mlir::bufferization::createOneShotBufferizePass());

#ifdef SD_MLIR_HAS_AFFINE_TO_STANDARD
    pm.addPass(mlir::createLowerAffinePass());
#endif

    // SCF → ControlFlow for structured control flow
    pm.addPass(SD_MLIR_CREATE_SCF_TO_CF_PASS());

    // Convert high-level dialects to SPIR-V
#ifdef SD_MLIR_CREATE_ARITH_TO_SPIRV_PASS
    pm.addPass(SD_MLIR_CREATE_ARITH_TO_SPIRV_PASS());
#endif

#ifdef SD_MLIR_HAS_MATH_TO_SPIRV
    pm.addPass(mlir::createConvertMathToSPIRVPass());
#endif

#ifdef SD_MLIR_HAS_FUNC_TO_SPIRV
    pm.addPass(mlir::createConvertFuncToSPIRVPass());
#endif

#ifdef SD_MLIR_HAS_MEMREF_TO_SPIRV
    pm.addPass(mlir::createConvertMemRefToSPIRVPass());
#endif

#ifdef SD_MLIR_HAS_SCF_TO_SPIRV
    // MLIR 20: renamed createConvertSCFToSPIRVPass() -> createSCFToSPIRV()
    pm.addPass(mlir::createSCFToSPIRV());
#endif

    // GPU dialect → SPIR-V conversion
#ifdef SD_MLIR_HAS_GPU_TO_SPIRV
    pm.addPass(mlir::createConvertGPUToSPIRVPass());
#endif

    // SPIR-V optimization passes
#ifdef SD_MLIR_HAS_SPIRV_PASSES
    pm.addNestedPass<mlir::spirv::ModuleOp>(
        mlir::spirv::createSPIRVLowerABIAttributesPass());
    pm.addNestedPass<mlir::spirv::ModuleOp>(
        mlir::spirv::createSPIRVUpdateVCEPass());
#endif

    // Convert GPU launch to Vulkan runtime calls
#ifdef SD_MLIR_HAS_GPU_TO_VULKAN
    pm.addPass(mlir::createConvertGpuLaunchFuncToVulkanLaunchFuncPass());
    pm.addPass(mlir::createConvertVulkanLaunchFuncToVulkanCallsPass());
#endif

    // Final LLVM lowering for host-side code
    pm.addPass(mlir::createConvertFuncToLLVMPass());
    pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
    pm.addPass(mlir::createConvertControlFlowToLLVMPass());
    pm.addPass(mlir::createArithToLLVMConversionPass());

    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
}

bool MLIREngine::compileToObjectFile(
    mlir::OwningOpRef<mlir::ModuleOp> module,
    const std::string& entryPoint,
    const std::string& outputPath,
    const MLIRCompileOptions& options) {

    if (!_initialized && !initialize()) {
        return false;
    }

    if (!module) {
        return false;
    }

    // Build the appropriate lowering pipeline based on target
    mlir::PassManager pm(_context.get());

    bool isArmTarget = (options.aotTarget == AOTTarget::AARCH64_LINUX ||
                        options.aotTarget == AOTTarget::AARCH64_ANDROID);

    if (isArmTarget) {
        buildARMCPUPipeline(pm, options);
    } else {
        buildCPUPipeline(pm, options);
    }

    // Run the lowering pipeline
    if (mlir::failed(pm.run(*module))) {
        llvm::errs() << "MLIREngine: AOT pass pipeline failed for target "
                     << getTargetTriple(options.aotTarget) << "\n";
        return false;
    }

    if (options.debugDumps) {
        llvm::errs() << "=== MLIR after lowering (AOT target: "
                     << getTargetTriple(options.aotTarget) << ") ===\n";
        module->dump();
    }

#if defined(SD_MLIR_HAS_LLVMIR_EXPORT) && defined(SD_MLIR_HAS_TARGET_MACHINE) && defined(SD_MLIR_HAS_TARGET_REGISTRY) && defined(SD_MLIR_HAS_LEGACY_PM)
    // Translate MLIR LLVM dialect → LLVM IR
    llvm::LLVMContext llvmCtx;
    auto llvmModule = mlir::translateModuleToLLVMIR(*module, llvmCtx);
    if (!llvmModule) {
        llvm::errs() << "MLIREngine: Failed to translate MLIR to LLVM IR\n";
        return false;
    }

    // Set target triple
    std::string triple = getTargetTriple(options.aotTarget);
#if LLVM_VERSION_MAJOR >= 22
    // Match the LLVM 22 API already used by the CUDA/Triton target path.
    llvmModule->setTargetTriple(llvm::Triple(triple));
#else
    llvmModule->setTargetTriple(triple);
#endif

    // Look up the target
    std::string error;
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target) {
        llvm::errs() << "MLIREngine: Failed to find target for triple " << triple
                     << ": " << error << "\n";
        return false;
    }

    // Configure CPU features based on target
    std::string cpu;
    std::string features;
    if (isArmTarget) {
        cpu = "generic";
        features = "+neon";
        if (options.armDotProduct) {
            features += ",+dotprod";
        }
        if (options.enableArmSVE) {
            features += ",+sve";
        }
    }

    // Create target machine. FP-op fusion pinned to Strict, as for the JIT (createStrictFusionEngine):
    // only explicit fma ops fuse.
    llvm::TargetOptions targetOpts;
    targetOpts.AllowFPOpFusion = llvm::FPOpFusion::Strict;
#if LLVM_VERSION_MAJOR >= 22
    auto targetMachine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(llvm::Triple(triple), cpu, features,
                                    targetOpts, llvm::Reloc::PIC_));
#else
    auto targetMachine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(triple, cpu, features,
                                    targetOpts, llvm::Reloc::PIC_));
#endif
    if (!targetMachine) {
        llvm::errs() << "MLIREngine: Failed to create target machine for " << triple << "\n";
        return false;
    }

    llvmModule->setDataLayout(targetMachine->createDataLayout());

    // Emit object file
    std::error_code ec;
    llvm::raw_fd_ostream os(outputPath, ec, llvm::sys::fs::OF_None);
    if (ec) {
        llvm::errs() << "MLIREngine: Failed to open output file " << outputPath
                     << ": " << ec.message() << "\n";
        return false;
    }

    llvm::legacy::PassManager emitPM;
    if (targetMachine->addPassesToEmitFile(emitPM, os, nullptr,
                                           llvm::CodeGenFileType::ObjectFile)) {
        llvm::errs() << "MLIREngine: Target machine can't emit object file\n";
        return false;
    }

    emitPM.run(*llvmModule);
    os.flush();

    return true;
#else
    llvm::errs() << "MLIREngine: AOT compilation not available (missing LLVM export/target headers)\n";
    return false;
#endif
}

std::string MLIREngine::generateCacheKey(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MLIRCompileOptions& options) {

    std::ostringstream ss;
    ss << opName << "_";

    // Add shapes
    for (const auto& shape : inputShapes) {
        for (int64_t dim : shape) {
            ss << dim << "x";
        }
        ss << "_";
    }

    // Add types
    for (int type : inputTypes) {
        ss << type << "_";
    }

    // Add relevant options
    ss << options.optLevel << "_"
       << options.enableVectorization << "_"
       << options.enableAffineOptimizations << "_"
       << options.enableX86Vector << "_"
       << options.enableAMX << "_"
       << options.enableArmNeon << "_"
       << options.enableArmSVE << "_"
       << options.enableArmSME << "_"
       << options.enableGPU << "_"
       << options.enableVulkan << "_"
       << static_cast<int>(options.aotTarget) << "_"
       << static_cast<int>(options.mobileGPU) << "_"
       << options.armTileSize;

    return ss.str();
}

mlir::OwningOpRef<mlir::ModuleOp> MLIREngine::createModuleForOp(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes) {

    // Resolve every operand's element type. inputTypes carries static_cast<int>(sd::DataType)
    // (see platform/mlir/mlirUtils.h), so map the sd::DataType enumerators, not ad-hoc numbers.
    // An unmapped dtype fails compilation: the former FLOAT32 default typed 1-byte BOOL buffers
    // as f32 memrefs, so loads and stores ran 4x past the buffer.
    auto i8Type = mlir::IntegerType::get(_context.get(), 8);
    std::vector<mlir::Type> inputElemTypes;
    for (size_t i = 0; i < inputShapes.size(); i++) {
        const int dt = i < inputTypes.size() ? inputTypes[i] : static_cast<int>(sd::DataType::FLOAT32);
        mlir::Type t = mlirElementTypeFor(_context.get(), dt);
        if (!t) {
            llvm::errs() << "MLIREngine::createModuleForOp: unsupported dtype " << dt << " for operand " << i
                         << " of '" << opName << "'\n";
            return mlir::OwningOpRef<mlir::ModuleOp>();
        }
        inputElemTypes.push_back(t);
    }
    mlir::Type elemType = mlir::Float32Type::get(_context.get());

    // Compute total elements for each input (flat 1D view); a dynamic dimension makes the length dynamic.
    std::vector<int64_t> inputLengths;
    bool dynamicOperand = false;
    for (auto& shape : inputShapes) {
        int64_t len = 1;
        for (auto d : shape) {
            if (mlir::ShapedType::isDynamic(d)) {
                len = mlir::ShapedType::kDynamic;
                dynamicOperand = true;
                break;
            }
            len *= d;
        }
        inputLengths.push_back(len);
    }

    // Determine output length based on op semantics
    int64_t outputLen = inputLengths.empty() ? 1 : inputLengths[0];

    // Look up op category
    const auto& table = sd::graph::getOpCategoryTable();
    auto catIt = table.find(opName);
    sd::graph::TritonOpCategory category = sd::graph::TritonOpCategory::UNSUPPORTED;
    if (catIt != table.end()) {
        category = catIt->second;
    }
    // Only the flat elementwise lowerings index by the runtime n_elements; every other category
    // bakes operand extents into the module.
    if (dynamicOperand && !isFlatElementwiseCategory(category)) {
        llvm::errs() << "MLIREngine::createModuleForOp: '" << opName << "' needs static operand extents\n";
        return mlir::OwningOpRef<mlir::ModuleOp>();
    }

    // For matmul, compute output length = M*N
    int64_t M = 0, N = 0, K = 0;
    if (category == sd::graph::TritonOpCategory::MATMUL && inputShapes.size() >= 2) {
        auto& shapeA = inputShapes[0];
        auto& shapeB = inputShapes[1];
        if (shapeA.size() >= 2 && shapeB.size() >= 2) {
            M = shapeA[shapeA.size() - 2];
            K = shapeA[shapeA.size() - 1];
            N = shapeB[shapeB.size() - 1];
            outputLen = M * N;
        }
    }

    // For reduction, output is typically 1 element (full reduction)
    if (category == sd::graph::TritonOpCategory::REDUCTION) {
        outputLen = 1;
    }

    // For convolution, compute output from shapes
    int64_t convOutLen = 0;
    std::vector<LongType> convInputShape, convFilterShape, convOutputShape;
    if (category == sd::graph::TritonOpCategory::CONVOLUTION && inputShapes.size() >= 2) {
        auto& inShape = inputShapes[0];  // [N,C,H,W]
        auto& fShape = inputShapes[1];   // [OC,IC,KH,KW]
        if (inShape.size() == 4 && fShape.size() == 4) {
            int64_t batchN = inShape[0], iC = inShape[1], iH = inShape[2], iW = inShape[3];
            int64_t oC = fShape[0], kH = fShape[2], kW = fShape[3];
            int64_t oH = iH - kH + 1;  // no padding, stride 1
            int64_t oW = iW - kW + 1;
            outputLen = batchN * oC * oH * oW;
            convInputShape = {batchN, iC, iH, iW};
            convFilterShape = {oC, iC, kH, kW};
            convOutputShape = {batchN, oC, oH, oW};
        }
    }

    // Value element type = the data operand's storage type. TERNARY's operand 0 is the BOOL
    // condition, so its data type is operand 1. Every other data operand must share the value
    // type; mixed-dtype operands have no lowering here.
    const bool ternaryCategory = category == sd::graph::TritonOpCategory::TERNARY;
    const size_t valueOperand = (ternaryCategory && inputElemTypes.size() > 1) ? 1 : 0;
    if (!inputElemTypes.empty()) elemType = inputElemTypes[valueOperand];
    for (size_t i = 0; i < inputElemTypes.size(); i++) {
        if (ternaryCategory && i == 0) {
            if (inputElemTypes[0] != i8Type) {
                llvm::errs() << "MLIREngine::createModuleForOp: '" << opName << "' condition must be BOOL\n";
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }
            continue;
        }
        if (inputElemTypes[i] != elemType) {
            llvm::errs() << "MLIREngine::createModuleForOp: mixed operand dtypes for '" << opName << "'\n";
            return mlir::OwningOpRef<mlir::ModuleOp>();
        }
    }
    // COMPARISON writes sd BOOL storage (one byte, 0/1); every other category writes the value type.
    const mlir::Type outputElemType =
        category == sd::graph::TritonOpCategory::COMPARISON ? mlir::Type(i8Type) : elemType;

    // Build the module
    mlir::OpBuilder builder(_context.get());
    auto loc = builder.getUnknownLoc();
    auto module = mlir::ModuleOp::create(loc);
    builder.setInsertionPointToEnd(module.getBody());

    // Function signature: all inputs as memref<?xT> + output memref + n_elements index
    llvm::SmallVector<mlir::Type, 8> argTypes;

    // Input memrefs (each in its own storage type)
    for (size_t i = 0; i < inputShapes.size(); i++) {
        argTypes.push_back(mlir::MemRefType::get({inputLengths[i]}, inputElemTypes[i]));
    }
    // Output memref
    argTypes.push_back(mlir::MemRefType::get({outputLen}, outputElemType));
    // n_elements index arg
    argTypes.push_back(mlir::IndexType::get(_context.get()));

    auto funcType = builder.getFunctionType(argTypes, {});
    auto func = builder.create<mlir::func::FuncOp>(loc, opName + "_kernel", funcType);
    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToEnd(entryBlock);

    // Extract arguments
    int argIdx = 0;
    std::vector<mlir::Value> inputMemrefs;
    for (size_t i = 0; i < inputShapes.size(); i++) {
        inputMemrefs.push_back(entryBlock->getArgument(argIdx++));
    }
    mlir::Value outputMemref = entryBlock->getArgument(argIdx++);
    mlir::Value nElements = entryBlock->getArgument(argIdx++);

    bool isFloatType = mlir::isa<mlir::FloatType>(elemType);
    // Every "no lowering for this operand set" exit goes through here: the module is erased and a
    // null module returned, so compilation FAILS. The former bare `break`s fell through to an empty
    // function body that "succeeded" without writing the output.
    auto failCompile = [&](const std::string& why) -> mlir::OwningOpRef<mlir::ModuleOp> {
        llvm::errs() << "MLIREngine::createModuleForOp('" << opName << "'): " << why << "\n";
        module.erase();
        return mlir::OwningOpRef<mlir::ModuleOp>();
    };

    // ─── Dispatch by category ───────────────────────────────────────────
    switch (category) {
        case sd::graph::TritonOpCategory::UNARY_ELEMENTWISE: {
            // for i in 0..n: output[i] = unary_op(input[i])
            std::string lowerOp = opName;
            std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                          [](unsigned char c) { return std::tolower(c); });
            // Only neg and square have integer lowerings; every other branch builds float
            // constants/ops (getFloatAttr on an integer type is invalid).
            const bool integerLowering = lowerOp == "neg" || lowerOp == "negate" || lowerOp == "square";
            if (inputMemrefs.empty() || (!isFloatType && !integerLowering)) {
                llvm::errs() << "MLIREngine::createModuleForOp: no unary lowering for '" << opName
                             << "' with this operand set/dtype\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto inVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            auto fconst = [&](double v) -> mlir::Value {
                return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, v));
            };
            // Native comparisons are C ternaries (a < b ? .. : ..): an ordered predicate is false
            // on NaN, exactly like the C comparison, so select() reproduces native NaN/-0 results.
            auto selectIf = [&](mlir::arith::CmpFPredicate p, mlir::Value a, mlir::Value b,
                                mlir::Value ifTrue, mlir::Value ifFalse) -> mlir::Value {
                auto c = builder.create<mlir::arith::CmpFOp>(loc, p, a, b);
                return builder.create<mlir::arith::SelectOp>(loc, c, ifTrue, ifFalse);
            };

            // sd_exp / sd_expm1 / sd_log / sd_log1p (templatemath.h) edge policies. Types narrower
            // than FLOAT32 evaluate in f32 and round once, like the HALF/BFLOAT16 specializations.
            const bool narrowFloat = isFloatType && elemType.getIntOrFloatBitWidth() < 32;
            const mlir::Type wideType = narrowFloat ? mlir::Type(builder.getF32Type()) : elemType;
            auto typedConst = [&](mlir::Type t, double v) -> mlir::Value {
                return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(t, v));
            };
            auto widen = [&](mlir::Value v) -> mlir::Value {
                if (!narrowFloat) return v;
                return builder.create<mlir::arith::ExtFOp>(loc, wideType, v);
            };
            // One rounding to the storage type; FLOAT16 exp-family results are first clamped to
            // the FLOAT16 max like sd_exp<float16> / sd_expm1<float16>.
            auto narrow = [&](mlir::Value w, bool clampHalfMax) -> mlir::Value {
                if (!narrowFloat) return w;
                if (clampHalfMax && mlir::isa<mlir::Float16Type>(elemType)) {
                    auto halfMax = typedConst(wideType, 65504.0);
                    w = selectIf(mlir::arith::CmpFPredicate::OGT, w, halfMax, halfMax, w);
                }
                return builder.create<mlir::arith::TruncFOp>(loc, elemType, w);
            };
            // sd_exp's argument clamp to [-88, 88] (NaN fails both ordered compares and passes).
            auto clampExpArg = [&](mlir::Value w) -> mlir::Value {
                auto hi = typedConst(wideType, 88.0);
                auto lo = typedConst(wideType, -88.0);
                auto c = selectIf(mlir::arith::CmpFPredicate::OGT, w, hi, hi, w);
                return selectIf(mlir::arith::CmpFPredicate::OLT, c, lo, lo, c);
            };
            auto sdExp = [&](mlir::Value x) -> mlir::Value {
                return narrow(builder.create<mlir::math::ExpOp>(loc, clampExpArg(widen(x))), true);
            };
            // sd_expm1: Kahan's expm1 = u == 1 ? x : (u - 1 == -1 ? -1 : (u - 1) * (x / log(u))),
            // u = exp(x), on the clamped argument (so u stays finite). math.expm1 is NOT used:
            // MathToLLVM and MathToSPIRV rewrite it to exp(x) - 1, which cancels near 0 (expm1(1e-10)
            // came out 0). u - 1 is exact, so the quotient restores the digits exp rounded away;
            // the engine's strict FP-fusion target keeps the multiply and divide separately rounded.
            auto sdExpm1 = [&](mlir::Value x) -> mlir::Value {
                auto c = clampExpArg(widen(x));
                auto one = typedConst(wideType, 1.0);
                auto minusOne = typedConst(wideType, -1.0);
                mlir::Value u = builder.create<mlir::math::ExpOp>(loc, c);
                mlir::Value um1 = builder.create<mlir::arith::SubFOp>(loc, u, one);
                mlir::Value logU = builder.create<mlir::math::LogOp>(loc, u);
                mlir::Value r = builder.create<mlir::arith::MulFOp>(
                    loc, um1, builder.create<mlir::arith::DivFOp>(loc, c, logU));
                r = selectIf(mlir::arith::CmpFPredicate::OEQ, um1, minusOne, minusOne, r);
                r = selectIf(mlir::arith::CmpFPredicate::OEQ, u, one, c, r);
                return narrow(r, true);
            };
            // sd_log1p: Kahan's log1p = u == 1 ? x : log(u) * (x / (u - 1)), u = 1 + x (the
            // log(u) == u arm is u = +inf, where the quotient is inf/inf). math.log1p is NOT used
            // (lowered to log(1 + x)). The pole x == -1 is sd_log(0) = log(SD_EPSILON) of the
            // storage-typed epsilon (p_log's substitution); x < -1 and NaN give NaN.
            auto sdLog1p = [&](mlir::Value x) -> mlir::Value {
                auto w = widen(x);
                auto one = typedConst(wideType, 1.0);
                mlir::Value u = builder.create<mlir::arith::AddFOp>(loc, one, w);
                mlir::Value logU = builder.create<mlir::math::LogOp>(loc, u);
                mlir::Value r = builder.create<mlir::arith::MulFOp>(
                    loc, logU, builder.create<mlir::arith::DivFOp>(
                                   loc, w, builder.create<mlir::arith::SubFOp>(loc, u, one)));
                r = selectIf(mlir::arith::CmpFPredicate::OEQ, logU, u, logU, r);
                r = selectIf(mlir::arith::CmpFPredicate::OEQ, u, one, w, r);
                mlir::Value pole = builder.create<mlir::math::LogOp>(loc, widen(fconst(SD_EPSILON)));
                r = selectIf(mlir::arith::CmpFPredicate::OEQ, w, typedConst(wideType, -1.0), pole, r);
                return narrow(r, false);
            };
            // sd_sigmoid: 1 / (1 + sd_exp(-x)) evaluated in float for HALF/BFLOAT16, rounded once.
            auto sdSigmoid = [&](mlir::Value x) -> mlir::Value {
                auto one = typedConst(wideType, 1.0);
                auto negX = builder.create<mlir::arith::NegFOp>(loc, widen(x));
                auto expNegX = builder.create<mlir::math::ExpOp>(loc, clampExpArg(negX));
                auto denom = builder.create<mlir::arith::AddFOp>(loc, one, expNegX);
                return narrow(builder.create<mlir::arith::DivFOp>(loc, one, denom), false);
            };
            // sd_softplus: (x > 0 ? x : 0) + sd_log1p(sd_exp(-|x|)), each step in the storage type.
            auto sdSoftplus = [&](mlir::Value x) -> mlir::Value {
                auto zeroConst = fconst(0.0);
                auto maxVal = selectIf(mlir::arith::CmpFPredicate::OGT, x, zeroConst, x, zeroConst);
                auto negAbs = builder.create<mlir::arith::NegFOp>(
                    loc, builder.create<mlir::math::AbsFOp>(loc, x));
                return builder.create<mlir::arith::AddFOp>(loc, maxVal, sdLog1p(sdExp(negAbs)));
            };
            // Round a wide (f32) value to the 16-bit storage type and widen it back: one T operation.
            auto storageRoundWide = [&](mlir::Value w) -> mlir::Value {
                if (!narrowFloat) return w;
                return widen(builder.create<mlir::arith::TruncFOp>(loc, elemType, w));
            };
            // sd_tanh<T, T> (templatemath.h). math.tanh is NOT used: MathToLLVM maps it to the
            // llvm.tanh intrinsic (a libm tanhf call) or leaves it unconverted, and neither is
            // native's pow formula. The specialization is chosen by T at compile time:
            // - T = float takes `template <> float sd_tanh(float)`: sign = copysignfk(1, x),
            //   p = powf((float)M_E, -(sign * x) * 2), sign * ((1 - p) / (1 + p)), so -0 stays -0.
            // - HALF / BFLOAT16 / DOUBLE take the generic x <= 0 ? neg_tanh : pos_tanh:
            //     neg_tanh: p = sd_pow((T)M_E, x * 2);  (p - 1) / (p + 1)
            //     pos_tanh: p = sd_pow((T)M_E, x * -2); (1 - p) / (1 + p)
            //   Each step is a T operation (16-bit T: computed in float, rounded to T; sd_pow<T> is
            //   powf on floats). -0 takes neg_tanh and gives +0; NaN fails x <= 0 and gives NaN.
            // math.powf lowers to llvm.pow, i.e. the same libm powf / pow native calls.
            auto sdTanh = [&](mlir::Value x) -> mlir::Value {
                constexpr double kE = 2.71828182845904523536;  // M_E
                if (mlir::isa<mlir::Float32Type>(elemType)) {
                    auto one = typedConst(elemType, 1.0);
                    mlir::Value sign = builder.create<mlir::math::CopySignOp>(loc, one, x);
                    mlir::Value av = builder.create<mlir::arith::MulFOp>(loc, sign, x);
                    mlir::Value exponent = builder.create<mlir::arith::MulFOp>(
                        loc, builder.create<mlir::arith::NegFOp>(loc, av), typedConst(elemType, 2.0));
                    mlir::Value p = builder.create<mlir::math::PowFOp>(
                        loc, typedConst(elemType, static_cast<double>(static_cast<float>(kE))), exponent);
                    mlir::Value ratio = builder.create<mlir::arith::DivFOp>(
                        loc, builder.create<mlir::arith::SubFOp>(loc, one, p),
                        builder.create<mlir::arith::AddFOp>(loc, one, p));
                    return builder.create<mlir::arith::MulFOp>(loc, sign, ratio);
                }
                mlir::Value w = widen(x);
                mlir::Value one = typedConst(wideType, 1.0);
                mlir::Value e = widen(typedConst(elemType, kE));  // (T)M_E
                auto arm = [&](bool negativeArm) -> mlir::Value {
                    mlir::Value exponent = storageRoundWide(builder.create<mlir::arith::MulFOp>(
                        loc, w, typedConst(wideType, negativeArm ? 2.0 : -2.0)));
                    mlir::Value p = storageRoundWide(builder.create<mlir::math::PowFOp>(loc, e, exponent));
                    mlir::Value num;
                    mlir::Value den;
                    if (negativeArm) {
                        num = storageRoundWide(builder.create<mlir::arith::SubFOp>(loc, p, one));
                        den = storageRoundWide(builder.create<mlir::arith::AddFOp>(loc, p, one));
                    } else {
                        num = storageRoundWide(builder.create<mlir::arith::SubFOp>(loc, one, p));
                        den = storageRoundWide(builder.create<mlir::arith::AddFOp>(loc, one, p));
                    }
                    // The quotient's T rounding is the narrow below.
                    return builder.create<mlir::arith::DivFOp>(loc, num, den);
                };
                mlir::Value negArm = arm(true);
                mlir::Value posArm = arm(false);
                mlir::Value r = selectIf(mlir::arith::CmpFPredicate::OLE, w, typedConst(wideType, 0.0),
                                         negArm, posArm);
                return narrow(r, false);
            };

            // Dispatch to specific unary op
            mlir::Value result;

            if (lowerOp == "exp") {
                result = sdExp(inVal);
            } else if (lowerOp == "log") {
                // sd_log: an exact zero becomes SD_EPSILON before log.
                auto safe = selectIf(mlir::arith::CmpFPredicate::OEQ, inVal, fconst(0.0), fconst(SD_EPSILON), inVal);
                result = builder.create<mlir::math::LogOp>(loc, safe);
            } else if (lowerOp == "sqrt") {
                result = builder.create<mlir::math::SqrtOp>(loc, inVal);
            } else if (lowerOp == "rsqrt") {
                // ops.h RSqrt: (Z)1 / sd_sqrt<X, Z>(x) — a rounded sqrt, then a divide. math.rsqrt
                // is NOT used: it may lower to an approximate reciprocal-sqrt instruction.
                auto sqrtVal = builder.create<mlir::math::SqrtOp>(loc, inVal);
                result = builder.create<mlir::arith::DivFOp>(loc, typedConst(elemType, 1.0), sqrtVal);
            } else if (lowerOp == "abs" && isFloatType) {
                result = builder.create<mlir::math::AbsFOp>(loc, inVal);
            } else if (lowerOp == "neg" || lowerOp == "negate") {
                if (isFloatType) {
                    result = builder.create<mlir::arith::NegFOp>(loc, inVal);
                } else {
                    auto zeroConst = builder.create<mlir::arith::ConstantOp>(
                        loc, builder.getIntegerAttr(elemType, 0));
                    result = builder.create<mlir::arith::SubIOp>(loc, zeroConst, inVal);
                }
            } else if (lowerOp == "tanh") {
                // ops.h Tanh: sd_tanh<X, X>(d1).
                result = sdTanh(inVal);
            } else if (lowerOp == "sin") {
                result = builder.create<mlir::math::SinOp>(loc, inVal);
            } else if (lowerOp == "cos") {
                result = builder.create<mlir::math::CosOp>(loc, inVal);
            } else if (lowerOp == "floor") {
                result = builder.create<mlir::math::FloorOp>(loc, inVal);
            } else if (lowerOp == "ceil") {
                result = builder.create<mlir::math::CeilOp>(loc, inVal);
            } else if (lowerOp == "round") {
                result = builder.create<mlir::math::RoundOp>(loc, inVal);
            } else if (lowerOp == "erf") {
                result = builder.create<mlir::math::ErfOp>(loc, inVal);
            } else if (lowerOp == "square") {
                result = isFloatType
                    ? (mlir::Value)builder.create<mlir::arith::MulFOp>(loc, inVal, inVal)
                    : (mlir::Value)builder.create<mlir::arith::MulIOp>(loc, inVal, inVal);
            } else if (lowerOp == "reciprocal") {
                auto oneConst = builder.create<mlir::arith::ConstantOp>(
                    loc, builder.getFloatAttr(elemType, 1.0));
                result = builder.create<mlir::arith::DivFOp>(loc, oneConst, inVal);
            } else if (lowerOp == "sigmoid") {
                result = sdSigmoid(inVal);
            } else if (lowerOp == "relu") {
                // Native scalar RELU with cutoff 0 (ops.h): x < 0 ? 0 : x. arith.maximumf would turn
                // -0 into +0; the select keeps native's -0 and NaN.
                auto zeroConst = fconst(0.0);
                result = selectIf(mlir::arith::CmpFPredicate::OLT, inVal, zeroConst, zeroConst, inVal);
            } else if (lowerOp == "relu6") {
                // Native RELU6 with cutoff 0 (ops.h): r = x < 0 ? 0 : x; r < 6 ? r : 6 (NaN -> 6).
                auto zeroConst = fconst(0.0);
                auto sixConst = fconst(6.0);
                auto r = selectIf(mlir::arith::CmpFPredicate::OLT, inVal, zeroConst, zeroConst, inVal);
                result = selectIf(mlir::arith::CmpFPredicate::OLT, r, sixConst, r, sixConst);
            } else if (lowerOp == "hardsigmoid" || lowerOp == "hard_sigmoid") {
                // Native HardSigmoid (ops.h): sd_min(1, sd_max(0, 0.2f*x + 0.5f)), with
                // sd_max(a,b) = a > b ? a : b and sd_min(a,b) = a < b ? a : b.
                auto t = builder.create<mlir::arith::AddFOp>(
                    loc, builder.create<mlir::arith::MulFOp>(loc, fconst(0.2f), inVal), fconst(0.5f));
                auto zeroConst = fconst(0.0);
                auto oneConst = fconst(1.0);
                auto m = selectIf(mlir::arith::CmpFPredicate::OGT, zeroConst, t, zeroConst, t);
                result = selectIf(mlir::arith::CmpFPredicate::OLT, oneConst, m, oneConst, m);
            } else if (lowerOp == "softsign") {
                // Native sd_softsign: x / (1 + |x|).
                auto denom = builder.create<mlir::arith::AddFOp>(
                    loc, fconst(1.0), builder.create<mlir::math::AbsFOp>(loc, inVal));
                result = builder.create<mlir::arith::DivFOp>(loc, inVal, denom);
            } else if (lowerOp == "selu") {
                // Native SELU (ops.h): x > 0 ? L*x : L*(A*sd_expm1(x)).
                auto lambdaC = fconst(1.0507009873554804934193349852946);
                auto alphaC = fconst(1.6732632423543772848170429916717);
                auto pos = builder.create<mlir::arith::MulFOp>(loc, lambdaC, inVal);
                auto aExpm1 = builder.create<mlir::arith::MulFOp>(loc, alphaC, sdExpm1(inVal));
                auto neg = builder.create<mlir::arith::MulFOp>(loc, lambdaC, aExpm1);
                result = selectIf(mlir::arith::CmpFPredicate::OGT, inVal, fconst(0.0), pos, neg);
            } else if (lowerOp == "gelu") {
                // "gelu" is transform::GELU (legacy op 53, as in CpuIRBuilder), the sigmoid form
                // (ops.h): d1 * sd_sigmoid<X, X>(static_cast<X>(1.702f) * d1). Each product is an X
                // operation, and sd_sigmoid evaluates in float and rounds to X once. The former
                // 0.5x(1 + tanh(0.7978845608(x + 0.044715x^3))) had PreciseGELU's shape (op 55),
                // with a truncated sqrt(2/pi) and math.tanh, so it matched neither op.
                auto scaled = builder.create<mlir::arith::MulFOp>(
                    loc, fconst(static_cast<double>(1.702f)), inVal);
                result = builder.create<mlir::arith::MulFOp>(loc, inVal, sdSigmoid(scaled));
            } else if (lowerOp == "silu" || lowerOp == "swish") {
                // Native silu/Swish: s = sigmoid(x) = 1 / (1 + exp(-x)) rounded to the storage
                // type, then x * s. The former single-rounding x / (1 + exp(-x)) differed by an ulp.
                result = builder.create<mlir::arith::MulFOp>(loc, inVal, sdSigmoid(inVal));
            } else if (lowerOp == "softplus") {
                // Native sd_softplus (stable): (x > 0 ? x : 0) + sd_log1p(sd_exp(-|x|)). log1p keeps
                // the e^x tail for x < 0 (softplus(-20) = 2.06e-9, not 0); the former
                // log(1 + exp(x)) also overflowed to +inf for x > ~88 (f32) where native returns x.
                result = sdSoftplus(inVal);
            } else if (lowerOp == "mish") {
                // Native Mish (ops.h): d1 * sd_tanh<X, X>(sd_softplus<X, X>(d1)) with the stable softplus.
                result = builder.create<mlir::arith::MulFOp>(loc, inVal, sdTanh(sdSoftplus(inVal)));
            } else if (lowerOp == "elu") {
                // Native sd_elu with alpha 1 (callers reject other alphas): x >= 0 ? x : sd_expm1(x).
                // OGE, not OGT: native keeps -0 on the identity branch.
                auto zeroConst = fconst(0.0);
                auto alphaConst = fconst(1.0);
                auto negPath = builder.create<mlir::arith::MulFOp>(loc, alphaConst, sdExpm1(inVal));
                result = selectIf(mlir::arith::CmpFPredicate::OGE, inVal, zeroConst, inVal, negPath);
            } else if (lowerOp == "log1p") {
                result = sdLog1p(inVal);
            } else if (lowerOp == "expm1") {
                result = sdExpm1(inVal);
            } else {
                // No lowering: fail compilation. The former identity fallback silently copied the
                // input for every table entry without a branch (softsign, relu6, selu, hardsigmoid,
                // sign, erfc, hardtanh, clipbyvalue, the *_scalar ops ...).
                llvm::errs() << "MLIREngine::createModuleForOp: no unary lowering for '" << opName << "'\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }

            builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        case sd::graph::TritonOpCategory::BINARY_ELEMENTWISE: {
            std::string lowerOp = opName;
            std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                          [](unsigned char c) { return std::tolower(c); });
            // pow/atan2 only have float lowerings (math dialect).
            const bool floatOnly = lowerOp == "pow" || lowerOp == "atan2";
            if (inputMemrefs.size() < 2 || (floatOnly && !isFloatType)) {
                llvm::errs() << "MLIREngine::createModuleForOp: binary '" << opName
                             << "' needs two operands" << (floatOnly ? " of a float dtype" : "") << "\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto lhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            auto rhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{iv});

            mlir::Value result;

            if (lowerOp == "add") {
                result = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::AddFOp>(loc, lhs, rhs) :
                    (mlir::Value)builder.create<mlir::arith::AddIOp>(loc, lhs, rhs);
            } else if (lowerOp == "subtract" || lowerOp == "sub") {
                result = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::SubFOp>(loc, lhs, rhs) :
                    (mlir::Value)builder.create<mlir::arith::SubIOp>(loc, lhs, rhs);
            } else if (lowerOp == "multiply" || lowerOp == "mul") {
                result = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::MulFOp>(loc, lhs, rhs) :
                    (mlir::Value)builder.create<mlir::arith::MulIOp>(loc, lhs, rhs);
            } else if (lowerOp == "divide" || lowerOp == "div" || lowerOp == "realdiv") {
                result = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::DivFOp>(loc, lhs, rhs) :
                    (mlir::Value)builder.create<mlir::arith::DivSIOp>(loc, lhs, rhs);
            } else if (lowerOp == "maximum" || lowerOp == "max") {
                // Native MaxPairwise = sd_max(a, b) = a > b ? a : b. arith.maximumf propagates NaN
                // from either side and orders -0 < +0; native returns b when a is NaN or a == b.
                if (isFloatType) {
                    auto c = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, lhs, rhs);
                    result = builder.create<mlir::arith::SelectOp>(loc, c, lhs, rhs);
                } else {
                    result = builder.create<mlir::arith::MaxSIOp>(loc, lhs, rhs);
                }
            } else if (lowerOp == "minimum" || lowerOp == "min") {
                // Native MinPairwise = sd_min(a, b) = a < b ? a : b.
                if (isFloatType) {
                    auto c = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, lhs, rhs);
                    result = builder.create<mlir::arith::SelectOp>(loc, c, lhs, rhs);
                } else {
                    result = builder.create<mlir::arith::MinSIOp>(loc, lhs, rhs);
                }
            } else if (lowerOp == "pow") {
                result = builder.create<mlir::math::PowFOp>(loc, lhs, rhs);
            } else if (lowerOp == "atan2") {
                result = builder.create<mlir::math::Atan2Op>(loc, lhs, rhs);
            } else if (lowerOp == "squareddifference" || lowerOp == "squared_difference" ||
                       lowerOp == "squaredsubtract") {
                // Native SquaredSubtract: (d1 - d2)^2.
                auto diff = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::SubFOp>(loc, lhs, rhs) :
                    (mlir::Value)builder.create<mlir::arith::SubIOp>(loc, lhs, rhs);
                result = isFloatType ?
                    (mlir::Value)builder.create<mlir::arith::MulFOp>(loc, diff, diff) :
                    (mlir::Value)builder.create<mlir::arith::MulIOp>(loc, diff, diff);
            } else {
                // No lowering: fail compilation. The former default-add silently computed lhs + rhs
                // for every unlisted binary op (prelu, floordiv, mod, ...).
                llvm::errs() << "MLIREngine::createModuleForOp: no binary lowering for '" << opName << "'\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }

            builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        case sd::graph::TritonOpCategory::COMPARISON: {
            std::string lowerOp = opName;
            std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                          [](unsigned char c) { return std::tolower(c); });

            // Native comparisons are the C operators (EqualTo ==, NotEqualTo !=, GreaterThan >, ...).
            // C != is TRUE for NaN operands, i.e. the UNORDERED predicate UNE; the former ONE made
            // not_equals(NaN, x) false. Every other C comparison is ordered.
            mlir::arith::CmpFPredicate fpred;
            mlir::arith::CmpIPredicate ipred;
            if (lowerOp == "greater" || lowerOp == "greater_than") {
                fpred = mlir::arith::CmpFPredicate::OGT; ipred = mlir::arith::CmpIPredicate::sgt;
            } else if (lowerOp == "less" || lowerOp == "less_than") {
                fpred = mlir::arith::CmpFPredicate::OLT; ipred = mlir::arith::CmpIPredicate::slt;
            } else if (lowerOp == "greater_equal") {
                fpred = mlir::arith::CmpFPredicate::OGE; ipred = mlir::arith::CmpIPredicate::sge;
            } else if (lowerOp == "less_equal") {
                fpred = mlir::arith::CmpFPredicate::OLE; ipred = mlir::arith::CmpIPredicate::sle;
            } else if (lowerOp == "equals" || lowerOp == "equal") {
                fpred = mlir::arith::CmpFPredicate::OEQ; ipred = mlir::arith::CmpIPredicate::eq;
            } else if (lowerOp == "not_equals" || lowerOp == "not_equal") {
                fpred = mlir::arith::CmpFPredicate::UNE; ipred = mlir::arith::CmpIPredicate::ne;
            } else {
                llvm::errs() << "MLIREngine::createModuleForOp: no comparison lowering for '" << opName << "'\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }
            if (inputMemrefs.size() < 2) {
                llvm::errs() << "MLIREngine::createModuleForOp: comparison '" << opName << "' needs two operands\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();
            }

            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto lhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            auto rhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{iv});

            mlir::Value cmp = isFloatType
                ? (mlir::Value)builder.create<mlir::arith::CmpFOp>(loc, fpred, lhs, rhs)
                : (mlir::Value)builder.create<mlir::arith::CmpIOp>(loc, ipred, lhs, rhs);
            // The output is the BOOL buffer (one byte per element, 0/1): widen i1 -> i8. The former
            // code stored a float 1.0/0.0 through an f32 memref into the 1-byte-per-element BOOL
            // output, writing 4x past its end.
            auto result = builder.create<mlir::arith::ExtUIOp>(loc, outputElemType, cmp);
            builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        case sd::graph::TritonOpCategory::REDUCTION: {
            // FULL reduction only (one output element): callers must reject axis reductions.
            if (inputMemrefs.empty() || !isFloatType) return failCompile("reduction needs one float operand");
            int64_t nElems = inputLengths[0];

            std::string lowerOp = opName;
            std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                          [](unsigned char c) { return std::tolower(c); });
            // Exact names only: the former substring match + default-sum made reduce_variance,
            // reduce_stdev, reduce_norm2, reduce_logsumexp, argmax, ... compute a plain SUM.
            enum class RedKind { Sum, Mean, Max, Min, Prod };
            RedKind kind;
            if (lowerOp == "reduce_sum" || lowerOp == "sum") kind = RedKind::Sum;
            else if (lowerOp == "reduce_mean" || lowerOp == "mean") kind = RedKind::Mean;
            else if (lowerOp == "reduce_max" || lowerOp == "max") kind = RedKind::Max;
            else if (lowerOp == "reduce_min" || lowerOp == "min") kind = RedKind::Min;
            else if (lowerOp == "reduce_prod" || lowerOp == "prod") kind = RedKind::Prod;
            else return failCompile("no reduction lowering");

            // Determine initial accumulator value
            double initVal = 0.0;
            // MAX/MIN use the TRUE identities (+-inf), as native reduce Max/Min (ops.h). The former
            // +-1e38 sat inside the float range, so a row at or beyond +-FLT_MAX / +-inf reduced to it.
            if (kind == RedKind::Max) initVal = -std::numeric_limits<double>::infinity();
            else if (kind == RedKind::Min) initVal = std::numeric_limits<double>::infinity();
            else if (kind == RedKind::Prod) initVal = 1.0;

            auto initConst = builder.create<mlir::arith::ConstantOp>(
                loc, builder.getFloatAttr(elemType, initVal));
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto nElemsConst = builder.create<mlir::arith::ConstantIndexOp>(loc, nElems);

            auto loop = builder.create<mlir::scf::ForOp>(
                loc, zero, nElemsConst, one, mlir::SmallVector<mlir::Value,1>{initConst.getResult()});
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto acc = loop.getRegionIterArg(0);
            auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});

            mlir::Value newAcc;
            if (kind == RedKind::Sum || kind == RedKind::Mean) {
                newAcc = builder.create<mlir::arith::AddFOp>(loc, acc, val);
            } else if (kind == RedKind::Max) {
                // Native reduce Max update = sd_max(old, x) = old > x ? old : x.
                auto c = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OGT, acc, val);
                newAcc = builder.create<mlir::arith::SelectOp>(loc, c, acc, val);
            } else if (kind == RedKind::Min) {
                // Native reduce Min update = sd_min(old, x) = old < x ? old : x.
                auto c = builder.create<mlir::arith::CmpFOp>(loc, mlir::arith::CmpFPredicate::OLT, acc, val);
                newAcc = builder.create<mlir::arith::SelectOp>(loc, c, acc, val);
            } else {
                newAcc = builder.create<mlir::arith::MulFOp>(loc, acc, val);
            }
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newAcc});

            builder.setInsertionPointAfter(loop);
            mlir::Value finalVal = loop.getResult(0);

            // For mean, divide by count
            if (kind == RedKind::Mean) {
                auto countF = builder.create<mlir::arith::ConstantOp>(
                    loc, builder.getFloatAttr(elemType, static_cast<double>(nElems)));
                finalVal = builder.create<mlir::arith::DivFOp>(loc, finalVal, countF);
            }

            auto zeroIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            builder.create<mlir::memref::StoreOp>(loc, finalVal, outputMemref, mlir::SmallVector<mlir::Value,1>{zeroIdx});
            break;
        }

        case sd::graph::TritonOpCategory::NORMALIZATION: {
            // Softmax / log_softmax over the WHOLE flattened tensor, mirroring the native VECTOR path
            // step for step (helpers/cpu/softmax.cpp softMaxForVector_, helpers/cpu/activations.cpp
            // logSoftMaxForVector_): same sequential order, same C-ternary max/min/clamps, same
            // sd_exp / sd_log edge policies. Callers must admit only shapes the native op sends down
            // that path (the platform CHECKs). FLOAT32/DOUBLE only: there AggregateType is the storage
            // type, so no widening step can differ from native. layer_norm / rms_norm have no
            // lowering: the former ones dropped gain/bias, ignored the eps tArg and normalized the
            // whole tensor, and no platform helper admits them.
            if (inputMemrefs.empty() || !(elemType.isF32() || elemType.isF64()))
                return failCompile("normalization needs one FLOAT32/DOUBLE operand");
            int64_t nElems = inputLengths[0];
            std::string lowerOp = opName;
            std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                          [](unsigned char c) { return std::tolower(c); });
            if (lowerOp != "softmax" && lowerOp != "log_softmax") {
                return failCompile("no normalization lowering");
            }
            const bool isF32 = elemType.isF32();

            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto nElemsConst = builder.create<mlir::arith::ConstantIndexOp>(loc, nElems);
            auto fconst = [&](double v) -> mlir::Value {
                return builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, v));
            };
            // Native comparisons are C ternaries: an ordered predicate is false on NaN like the C one.
            auto selectIf = [&](mlir::arith::CmpFPredicate p, mlir::Value a, mlir::Value b,
                                mlir::Value ifTrue, mlir::Value ifFalse) -> mlir::Value {
                auto c = builder.create<mlir::arith::CmpFOp>(loc, p, a, b);
                return builder.create<mlir::arith::SelectOp>(loc, c, ifTrue, ifFalse);
            };
            auto load = [&](mlir::Value memref, mlir::Value iv) -> mlir::Value {
                return builder.create<mlir::memref::LoadOp>(loc, memref, mlir::SmallVector<mlir::Value,1>{iv});
            };
            // sd_exp<AccT, AccT>: argument clamped to [-88, 88] (NaN passes), then libm exp.
            auto sdExp = [&](mlir::Value x) -> mlir::Value {
                auto c = selectIf(mlir::arith::CmpFPredicate::OGT, x, fconst(88.0), fconst(88.0), x);
                c = selectIf(mlir::arith::CmpFPredicate::OLT, c, fconst(-88.0), fconst(-88.0), c);
                return builder.create<mlir::math::ExpOp>(loc, c);
            };
            // -DataTypeUtils::max<AccT>(), the native running-max seed (FLT_MAX / DBL_MAX exactly).
            const double lowest = isF32 ? -static_cast<double>(std::numeric_limits<float>::max())
                                        : -std::numeric_limits<double>::max();
            // sd_max(acc, v) = acc > v ? acc : v.
            auto sdMaxAcc = [&](mlir::Value acc, mlir::Value v) -> mlir::Value {
                return selectIf(mlir::arith::CmpFPredicate::OGT, acc, v, acc, v);
            };

            if (lowerOp == "softmax") {
                // Classify at the operand's computation width. Narrowing a finite DOUBLE to
                // FLOAT here would incorrectly legalize it as infinity.
                auto nonFinite = [&](mlir::Value v) -> mlir::Value {
                    auto magnitude = builder.create<mlir::math::AbsFOp>(loc, v);
                    auto infinity = fconst(std::numeric_limits<double>::infinity());
                    return builder.create<mlir::arith::CmpFOp>(
                        loc, mlir::arith::CmpFPredicate::UGE, magnitude, infinity);
                };

                // Pass 1: max over the finite values; a row with none (max still at the seed) uses 0.
                auto maxLoop = builder.create<mlir::scf::ForOp>(
                    loc, zero, nElemsConst, one, mlir::SmallVector<mlir::Value,1>{fconst(lowest)});
                {
                    builder.setInsertionPointToStart(maxLoop.getBody());
                    auto acc = maxLoop.getRegionIterArg(0);
                    auto val = load(inputMemrefs[0], maxLoop.getInductionVar());
                    mlir::Value newMax = builder.create<mlir::arith::SelectOp>(loc, nonFinite(val), acc, sdMaxAcc(acc, val));
                    builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newMax});
                }
                builder.setInsertionPointAfter(maxLoop);
                mlir::Value maxVal = selectIf(mlir::arith::CmpFPredicate::OEQ, maxLoop.getResult(0), fconst(lowest),
                                              fconst(0.0), maxLoop.getResult(0));

                // Pass 2: out[i] = sd_exp(clamp(v - max, -88, 88)) and sum += it, where a non-finite
                // v becomes (v > 0 || NaN) ? 88 + max : -88 + max.
                auto sumLoop = builder.create<mlir::scf::ForOp>(
                    loc, zero, nElemsConst, one, mlir::SmallVector<mlir::Value,1>{fconst(0.0)});
                {
                    builder.setInsertionPointToStart(sumLoop.getBody());
                    auto iv = sumLoop.getInductionVar();
                    auto acc = sumLoop.getRegionIterArg(0);
                    auto val = load(inputMemrefs[0], iv);
                    auto high = builder.create<mlir::arith::AddFOp>(loc, fconst(88.0), maxVal);
                    auto low = builder.create<mlir::arith::AddFOp>(loc, fconst(-88.0), maxVal);
                    auto mapped = selectIf(mlir::arith::CmpFPredicate::UGT, val, fconst(0.0), high, low);
                    mlir::Value v = builder.create<mlir::arith::SelectOp>(loc, nonFinite(val), mapped, val);
                    mlir::Value diff = builder.create<mlir::arith::SubFOp>(loc, v, maxVal);
                    // sd_max(-88, sd_min(88, diff)).
                    diff = selectIf(mlir::arith::CmpFPredicate::OLT, fconst(88.0), diff, fconst(88.0), diff);
                    diff = selectIf(mlir::arith::CmpFPredicate::OGT, fconst(-88.0), diff, fconst(-88.0), diff);
                    auto r = sdExp(diff);
                    builder.create<mlir::memref::StoreOp>(loc, r, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
                    auto newSum = builder.create<mlir::arith::AddFOp>(loc, acc, r);
                    builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newSum});
                }
                builder.setInsertionPointAfter(sumLoop);
                // sum = sd_max(sum, (AccT) 1e-6f): the FLOAT literal, widened for DOUBLE.
                auto eps = fconst(static_cast<double>(1e-6f));
                mlir::Value sumVal = selectIf(mlir::arith::CmpFPredicate::OGT, sumLoop.getResult(0), eps,
                                              sumLoop.getResult(0), eps);

                // Pass 3: out[i] /= sum.
                auto normLoop = builder.create<mlir::scf::ForOp>(loc, zero, nElemsConst, one);
                {
                    builder.setInsertionPointToStart(normLoop.getBody());
                    auto iv = normLoop.getInductionVar();
                    auto q = builder.create<mlir::arith::DivFOp>(loc, load(outputMemref, iv), sumVal);
                    builder.create<mlir::memref::StoreOp>(loc, q, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
                }
                builder.setInsertionPointAfter(normLoop);
            } else {
                // log_softmax: max = sd_max over every value (NaN included, as the C ternary treats
                // it), sum += sd_exp(v - max), out = (v - max) - sd_log(sum).
                auto maxLoop = builder.create<mlir::scf::ForOp>(
                    loc, zero, nElemsConst, one, mlir::SmallVector<mlir::Value,1>{fconst(lowest)});
                {
                    builder.setInsertionPointToStart(maxLoop.getBody());
                    auto acc = maxLoop.getRegionIterArg(0);
                    auto val = load(inputMemrefs[0], maxLoop.getInductionVar());
                    builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{sdMaxAcc(acc, val)});
                }
                builder.setInsertionPointAfter(maxLoop);
                mlir::Value maxVal = maxLoop.getResult(0);

                auto sumLoop = builder.create<mlir::scf::ForOp>(
                    loc, zero, nElemsConst, one, mlir::SmallVector<mlir::Value,1>{fconst(0.0)});
                {
                    builder.setInsertionPointToStart(sumLoop.getBody());
                    auto acc = sumLoop.getRegionIterArg(0);
                    auto val = load(inputMemrefs[0], sumLoop.getInductionVar());
                    auto shifted = builder.create<mlir::arith::SubFOp>(loc, val, maxVal);
                    auto newSum = builder.create<mlir::arith::AddFOp>(loc, acc, sdExp(shifted));
                    builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newSum});
                }
                builder.setInsertionPointAfter(sumLoop);
                // sd_log: an exact zero becomes SD_EPSILON before log.
                mlir::Value sumVal = sumLoop.getResult(0);
                auto safeSum = selectIf(mlir::arith::CmpFPredicate::OEQ, sumVal, fconst(0.0), fconst(SD_EPSILON), sumVal);
                mlir::Value logSum = builder.create<mlir::math::LogOp>(loc, safeSum);

                auto normLoop = builder.create<mlir::scf::ForOp>(loc, zero, nElemsConst, one);
                {
                    builder.setInsertionPointToStart(normLoop.getBody());
                    auto iv = normLoop.getInductionVar();
                    auto shifted = builder.create<mlir::arith::SubFOp>(loc, load(inputMemrefs[0], iv), maxVal);
                    auto result = builder.create<mlir::arith::SubFOp>(loc, shifted, logSum);
                    builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
                }
                builder.setInsertionPointAfter(normLoop);
            }
            break;
        }

        case sd::graph::TritonOpCategory::MATMUL: {
            // C[i,j] = sum_k A[i,k] * B[k,j] -- plain rank-2 row-major, no transposes, no batch.
            if (inputMemrefs.size() < 2 || M == 0 || N == 0 || K == 0 || !isFloatType ||
                inputShapes[0].size() != 2 || inputShapes[1].size() != 2 || inputShapes[1][0] != K) {
                return failCompile("matmul lowering needs two rank-2 float operands [M,K] x [K,N]");
            }

            auto zeroIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto oneIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto mConst = builder.create<mlir::arith::ConstantIndexOp>(loc, M);
            auto nConst = builder.create<mlir::arith::ConstantIndexOp>(loc, N);
            auto kConst = builder.create<mlir::arith::ConstantIndexOp>(loc, K);
            auto zeroF = builder.create<mlir::arith::ConstantOp>(
                loc, builder.getFloatAttr(elemType, 0.0));

            // Zero-initialize output
            auto initLoop = builder.create<mlir::scf::ForOp>(
                loc, zeroIdx, builder.create<mlir::arith::ConstantIndexOp>(loc, M * N), oneIdx);
            {
                builder.setInsertionPointToStart(initLoop.getBody());
                builder.create<mlir::memref::StoreOp>(loc, zeroF, outputMemref,
                    mlir::SmallVector<mlir::Value,1>{initLoop.getInductionVar()});
            }
            builder.setInsertionPointAfter(initLoop);

            // Triple nested loop
            auto iLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, mConst, oneIdx);
            {
                builder.setInsertionPointToStart(iLoop.getBody());
                auto i = iLoop.getInductionVar();

                auto jLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, nConst, oneIdx);
                {
                    builder.setInsertionPointToStart(jLoop.getBody());
                    auto j = jLoop.getInductionVar();

                    // Load current C[i,j]
                    auto cIdx = builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc, i, nConst), j);
                    auto cVal = builder.create<mlir::memref::LoadOp>(loc, outputMemref,
                        mlir::SmallVector<mlir::Value,1>{cIdx});

                    // Inner accumulation loop over K
                    auto kLoop = builder.create<mlir::scf::ForOp>(
                        loc, zeroIdx, kConst, oneIdx, mlir::SmallVector<mlir::Value,1>{cVal.getResult()});
                    {
                        builder.setInsertionPointToStart(kLoop.getBody());
                        auto k = kLoop.getInductionVar();
                        auto acc = kLoop.getRegionIterArg(0);

                        // A[i,k] = A[i*K + k]
                        auto aIdx = builder.create<mlir::arith::AddIOp>(loc,
                            builder.create<mlir::arith::MulIOp>(loc, i, kConst), k);
                        auto aVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0],
                            mlir::SmallVector<mlir::Value,1>{aIdx});

                        // B[k,j] = B[k*N + j]
                        auto bIdx = builder.create<mlir::arith::AddIOp>(loc,
                            builder.create<mlir::arith::MulIOp>(loc, k, nConst), j);
                        auto bVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1],
                            mlir::SmallVector<mlir::Value,1>{bIdx});

                        auto prod = builder.create<mlir::arith::MulFOp>(loc, aVal, bVal);
                        auto newAcc = builder.create<mlir::arith::AddFOp>(loc, acc, prod);
                        builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newAcc});
                    }
                    builder.setInsertionPointAfter(kLoop);

                    // Store C[i,j]
                    auto finalCIdx = builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc, i, nConst), j);
                    builder.create<mlir::memref::StoreOp>(loc, kLoop.getResult(0), outputMemref,
                        mlir::SmallVector<mlir::Value,1>{finalCIdx});
                }
                builder.setInsertionPointAfter(jLoop);
            }
            builder.setInsertionPointAfter(iLoop);
            break;
        }

        case sd::graph::TritonOpCategory::IDENTITY:
        case sd::graph::TritonOpCategory::CAST: {
            // Simple copy: output[i] = input[i]. A CAST between dtypes was rejected above
            // (mixed operand dtypes / output = value type), so this is a same-type copy only.
            if (inputMemrefs.empty()) return failCompile("copy needs one operand");
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            builder.create<mlir::memref::StoreOp>(loc, val, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        case sd::graph::TritonOpCategory::TERNARY: {
            // where/select: output[i] = cond[i] ? a[i] : b[i]
            if (inputMemrefs.size() < 3) return failCompile("select needs condition + two operands");
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto cond = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            auto ifTrue = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{iv});
            auto ifFalse = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[2], mlir::SmallVector<mlir::Value,1>{iv});
            // The condition is sd BOOL storage (i8, checked above): true = non-zero byte.
            auto zeroB = builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(i8Type, 0));
            auto condBool = builder.create<mlir::arith::CmpIOp>(
                loc, mlir::arith::CmpIPredicate::ne, cond, zeroB);
            auto result = builder.create<mlir::arith::SelectOp>(loc, condBool, ifTrue, ifFalse);
            builder.create<mlir::memref::StoreOp>(loc, result, outputMemref, mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        default: {
            // Unsupported op category — return nullptr to signal compilation failure.
            // The caller (compile/executeMlir) will gracefully handle the nullptr.
            return failCompile("unsupported op category " + std::to_string(static_cast<int>(category)));
        }
    }

    // Add return
    builder.create<mlir::func::ReturnOp>(loc);
    return module;
}

mlir::OwningOpRef<mlir::ModuleOp> MLIREngine::createModuleForOp(
    const std::string& opName,
    const std::vector<std::vector<int64_t>>& inputShapes,
    const std::vector<int>& inputTypes,
    const MlirOpParams& params) {

    // Resolve element type from first input's dtype (sd::DataType enumerators,
    // as passed by platform/mlir/mlirUtils.h). An unmapped dtype fails compilation (the former
    // FLOAT32 default mistyped BOOL/INT8/UINT8 buffers and ran loads/stores past their end).
    int dtype = (!inputTypes.empty()) ? inputTypes[0] : static_cast<int>(sd::DataType::FLOAT32);
    mlir::Type elemType = mlirElementTypeFor(_context.get(), dtype);
    if (!elemType) {
        llvm::errs() << "MLIREngine::createModuleForOp: unsupported dtype " << dtype << " for '" << opName << "'\n";
        return mlir::OwningOpRef<mlir::ModuleOp>();
    }

    // Compute total elements for each input (flat 1D view)
    std::vector<int64_t> inputLengths;
    for (auto& shape : inputShapes) {
        int64_t len = 1;
        for (auto d : shape) len *= d;
        inputLengths.push_back(len);
    }

    // Determine output lengths from params.outputShapes or fallback
    std::vector<int64_t> outputLengths;
    int numOutputs = std::max(params.numOutputs, 1);
    if (!params.outputShapes.empty()) {
        for (auto& os : params.outputShapes) {
            int64_t len = 1;
            for (auto d : os) len *= d;
            outputLengths.push_back(len);
        }
    }
    // Pad with first input length if not enough output shapes provided
    while (static_cast<int>(outputLengths.size()) < numOutputs) {
        outputLengths.push_back(inputLengths.empty() ? 1 : inputLengths[0]);
    }

    // Look up op category
    const auto& table = sd::graph::getOpCategoryTable();
    auto catIt = table.find(opName);
    sd::graph::TritonOpCategory category = sd::graph::TritonOpCategory::UNSUPPORTED;
    if (catIt != table.end()) {
        category = catIt->second;
    }

    // For categories already handled by the base overload without needing params,
    // delegate to it (UNARY, BINARY, COMPARISON, REDUCTION, NORMALIZATION, MATMUL, IDENTITY, CAST, TERNARY)
    switch (category) {
        case sd::graph::TritonOpCategory::UNARY_ELEMENTWISE:
        case sd::graph::TritonOpCategory::BINARY_ELEMENTWISE:
        case sd::graph::TritonOpCategory::COMPARISON:
        case sd::graph::TritonOpCategory::REDUCTION:
        case sd::graph::TritonOpCategory::NORMALIZATION:
        case sd::graph::TritonOpCategory::MATMUL:
        case sd::graph::TritonOpCategory::IDENTITY:
        case sd::graph::TritonOpCategory::CAST:
        case sd::graph::TritonOpCategory::TERNARY:
            return createModuleForOp(opName, inputShapes, inputTypes);
        default:
            break;
    }

    // Build the module for categories that need extended params
    mlir::OpBuilder builder(_context.get());
    auto loc = builder.getUnknownLoc();
    auto module = mlir::ModuleOp::create(loc);
    builder.setInsertionPointToEnd(module.getBody());

    auto memrefType1D = [&](int64_t len) {
        return mlir::MemRefType::get({len}, elemType);
    };

    // Gather- and scatter-family ops read input 1 as an index tensor whose dtype
    // is independent of the data dtype (e.g. FLOAT32 table + INT64 ids). Typing
    // it with the data element type would reinterpret the id bits, so the index
    // operand gets its own element type.
    const bool gatherFamilyOp =
        (opName == "gather" || opName == "gather_nd" || opName == "embedding_lookup" ||
         opName == "scatter_update" || opName == "scatter_nd" || opName == "scatter_nd_update");
    mlir::Type indexElemType = elemType;
    if (gatherFamilyOp && inputTypes.size() > 1) {
        indexElemType = mlirElementTypeFor(_context.get(), inputTypes[1]);
        if (!indexElemType) {
            llvm::errs() << "MLIREngine::createModuleForOp: unsupported index dtype " << inputTypes[1]
                         << " for '" << opName << "'\n";
            module.erase();
            return mlir::OwningOpRef<mlir::ModuleOp>();
        }
    }
    const bool indexIsFloat = mlir::isa<mlir::FloatType>(indexElemType);

    // Function signature: input memrefs + output memrefs + n_elements index
    llvm::SmallVector<mlir::Type, 16> argTypes;
    for (size_t i = 0; i < inputShapes.size(); i++) {
        if (gatherFamilyOp && i == 1) {
            argTypes.push_back(mlir::MemRefType::get({inputLengths[i]}, indexElemType));
        } else {
            argTypes.push_back(memrefType1D(inputLengths[i]));
        }
    }
    for (int i = 0; i < numOutputs; i++) {
        argTypes.push_back(memrefType1D(outputLengths[i]));
    }
    argTypes.push_back(mlir::IndexType::get(_context.get()));

    auto funcType = builder.getFunctionType(argTypes, {});
    auto func = builder.create<mlir::func::FuncOp>(loc, opName + "_kernel", funcType);
    auto* entryBlock = func.addEntryBlock();
    builder.setInsertionPointToEnd(entryBlock);

    // Extract arguments
    int argIdx = 0;
    std::vector<mlir::Value> inputMemrefs;
    for (size_t i = 0; i < inputShapes.size(); i++) {
        inputMemrefs.push_back(entryBlock->getArgument(argIdx++));
    }
    std::vector<mlir::Value> outputMemrefs;
    for (int i = 0; i < numOutputs; i++) {
        outputMemrefs.push_back(entryBlock->getArgument(argIdx++));
    }
    mlir::Value nElements = entryBlock->getArgument(argIdx++);

    bool isFloatType = mlir::isa<mlir::FloatType>(elemType);
    // Every "no exact lowering for this operand set" exit: erase the module and FAIL compilation so
    // the native op runs. The former bare `break`s / copy / zero-fill fallbacks returned a kernel
    // that "succeeded" with an unwritten or wrong output.
    auto failCompile = [&](const std::string& why) -> mlir::OwningOpRef<mlir::ModuleOp> {
        llvm::errs() << "MLIREngine::createModuleForOp(params, '" << opName << "'): " << why << "\n";
        module.erase();
        return mlir::OwningOpRef<mlir::ModuleOp>();
    };

    // Lowercase op name for dispatch
    std::string lowerOp = opName;
    std::transform(lowerOp.begin(), lowerOp.end(), lowerOp.begin(),
                  [](unsigned char c) { return std::tolower(c); });

    switch (category) {
        case sd::graph::TritonOpCategory::CONVOLUTION: {
            // Conv2d: input[N,C,H,W] * filter[OC,IC,KH,KW] -> output[N,OC,OH,OW]
            if (inputMemrefs.size() < 2 || inputShapes.size() < 2 || !isFloatType)
                return failCompile("conv needs float input + weights");
            if (inputShapes[0].size() != 4 || inputShapes[1].size() != 4)
                return failCompile("conv lowering is rank-4 only");

            auto& inShape = inputShapes[0];
            auto& fShape = inputShapes[1];
            int64_t batchN = inShape[0], iC = inShape[1], iH = inShape[2], iW = inShape[3];
            int64_t oC = fShape[0], kH = fShape[2], kW = fShape[3];

            // Extract stride/padding/dilation from iArgs (default: stride=1, pad=0, dilation=1)
            int64_t sH = params.iArgs.size() > 0 ? params.iArgs[0] : 1;
            int64_t sW = params.iArgs.size() > 1 ? params.iArgs[1] : 1;
            int64_t pH = params.iArgs.size() > 2 ? params.iArgs[2] : 0;
            int64_t pW = params.iArgs.size() > 3 ? params.iArgs[3] : 0;
            int64_t dH = params.iArgs.size() > 4 ? params.iArgs[4] : 1;
            int64_t dW = params.iArgs.size() > 5 ? params.iArgs[5] : 1;

            // Engine contract, NOT the declarable conv2d iArg layout (kH,kW,sH,sW,pH,pW,dH,dW,same,
            // format,wFormat): iArgs here are sH,sW,pH,pW,dH,dW, explicit symmetric padding, NCHW
            // input, [oC,iC,kH,kW] weights, no bias. No declarable helper routes conv2d here (the
            // former platform/mlir/nn helpers passed the declarable iArgs straight through).
            if (fShape[1] != iC) return failCompile("conv weights must be [oC,iC,kH,kW]");
            if (sH <= 0 || sW <= 0 || dH <= 0 || dW <= 0 || pH < 0 || pW < 0)
                return failCompile("conv stride/dilation must be positive and padding non-negative");
            int64_t oH = (iH + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
            int64_t oW = (iW + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
            if (oH <= 0 || oW <= 0) return failCompile("conv output extent is empty");
            // The kernel writes batchN*oC*oH*oW elements; a caller-provided output of any other
            // shape would be overrun or left partially unwritten.
            if (params.outputShapes.empty() ||
                params.outputShapes[0] != std::vector<int64_t>{batchN, oC, oH, oW})
                return failCompile("conv output shape must be [N,oC,oH,oW] for the engine's geometry");

            auto zeroIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto oneIdx = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto zeroF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0));

            // Zero-init output
            auto outLen = builder.create<mlir::arith::ConstantIndexOp>(loc, batchN * oC * oH * oW);
            auto initLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, outLen, oneIdx);
            {
                builder.setInsertionPointToStart(initLoop.getBody());
                builder.create<mlir::memref::StoreOp>(loc, zeroF, outputMemrefs[0],
                    mlir::SmallVector<mlir::Value,1>{initLoop.getInductionVar()});
            }
            builder.setInsertionPointAfter(initLoop);

            // Conv2d: for n, oc, oh, ow, ic, kh, kw
            auto batchConst = builder.create<mlir::arith::ConstantIndexOp>(loc, batchN);
            auto ocConst = builder.create<mlir::arith::ConstantIndexOp>(loc, oC);
            auto ohConst = builder.create<mlir::arith::ConstantIndexOp>(loc, oH);
            auto owConst = builder.create<mlir::arith::ConstantIndexOp>(loc, oW);
            auto icConst = builder.create<mlir::arith::ConstantIndexOp>(loc, iC);
            auto khConst = builder.create<mlir::arith::ConstantIndexOp>(loc, kH);
            auto kwConst = builder.create<mlir::arith::ConstantIndexOp>(loc, kW);

            // Stride/padding/dilation constants
            auto sHConst = builder.create<mlir::arith::ConstantIndexOp>(loc, sH);
            auto sWConst = builder.create<mlir::arith::ConstantIndexOp>(loc, sW);
            auto pHConst = builder.create<mlir::arith::ConstantIndexOp>(loc, pH);
            auto pWConst = builder.create<mlir::arith::ConstantIndexOp>(loc, pW);
            auto dHConst = builder.create<mlir::arith::ConstantIndexOp>(loc, dH);
            auto dWConst = builder.create<mlir::arith::ConstantIndexOp>(loc, dW);

            // Layout constants for index computation
            auto iCConst_idx = builder.create<mlir::arith::ConstantIndexOp>(loc, iC);
            auto iHConst = builder.create<mlir::arith::ConstantIndexOp>(loc, iH);
            auto iWConst = builder.create<mlir::arith::ConstantIndexOp>(loc, iW);
            auto ocConst2 = builder.create<mlir::arith::ConstantIndexOp>(loc, oC);
            auto oHConst2 = builder.create<mlir::arith::ConstantIndexOp>(loc, oH);
            auto oWConst2 = builder.create<mlir::arith::ConstantIndexOp>(loc, oW);
            auto fIcConst = builder.create<mlir::arith::ConstantIndexOp>(loc, iC);
            auto fKhConst = builder.create<mlir::arith::ConstantIndexOp>(loc, kH);
            auto fKwConst = builder.create<mlir::arith::ConstantIndexOp>(loc, kW);

            // 7-deep nested loop: n, oc, oh, ow, ic, kh, kw
            auto nLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, batchConst, oneIdx);
            builder.setInsertionPointToStart(nLoop.getBody());
            auto n = nLoop.getInductionVar();

            auto ocLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, ocConst, oneIdx);
            builder.setInsertionPointToStart(ocLoop.getBody());
            auto oc = ocLoop.getInductionVar();

            auto ohLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, ohConst, oneIdx);
            builder.setInsertionPointToStart(ohLoop.getBody());
            auto oh = ohLoop.getInductionVar();

            auto owLoop = builder.create<mlir::scf::ForOp>(loc, zeroIdx, owConst, oneIdx);
            builder.setInsertionPointToStart(owLoop.getBody());
            auto ow = owLoop.getInductionVar();

            // Load current output value: out[n,oc,oh,ow]
            // outIdx = ((n * oC + oc) * oH + oh) * oW + ow
            auto outIdx = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::MulIOp>(loc,
                    builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc,
                            builder.create<mlir::arith::AddIOp>(loc,
                                builder.create<mlir::arith::MulIOp>(loc, n, ocConst2), oc),
                            oHConst2), oh),
                    oWConst2), ow);
            auto curOut = builder.create<mlir::memref::LoadOp>(loc, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{outIdx});

            // Inner loops: ic, kh, kw accumulate
            auto icLoop = builder.create<mlir::scf::ForOp>(
                loc, zeroIdx, icConst, oneIdx, mlir::SmallVector<mlir::Value,1>{curOut.getResult()});
            builder.setInsertionPointToStart(icLoop.getBody());
            auto ic = icLoop.getInductionVar();
            auto acc1 = icLoop.getRegionIterArg(0);

            auto khLoop = builder.create<mlir::scf::ForOp>(
                loc, zeroIdx, khConst, oneIdx, mlir::SmallVector<mlir::Value,1>{acc1});
            builder.setInsertionPointToStart(khLoop.getBody());
            auto kh = khLoop.getInductionVar();
            auto acc2 = khLoop.getRegionIterArg(0);

            auto kwLoop = builder.create<mlir::scf::ForOp>(
                loc, zeroIdx, kwConst, oneIdx, mlir::SmallVector<mlir::Value,1>{acc2});
            builder.setInsertionPointToStart(kwLoop.getBody());
            auto kw = kwLoop.getInductionVar();
            auto acc3 = kwLoop.getRegionIterArg(0);

            // ih = oh * sH - pH + kh * dH
            auto ih = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::SubIOp>(loc,
                    builder.create<mlir::arith::MulIOp>(loc, oh, sHConst), pHConst),
                builder.create<mlir::arith::MulIOp>(loc, kh, dHConst));
            // iw = ow * sW - pW + kw * dW
            auto iw = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::SubIOp>(loc,
                    builder.create<mlir::arith::MulIOp>(loc, ow, sWConst), pWConst),
                builder.create<mlir::arith::MulIOp>(loc, kw, dWConst));

            // Bounds check: 0 <= ih < iH && 0 <= iw < iW
            auto ihGe0 = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, ih, zeroIdx);
            auto ihLtH = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, ih, iHConst);
            auto iwGe0 = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::sge, iw, zeroIdx);
            auto iwLtW = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, iw, iWConst);
            auto inBounds = builder.create<mlir::arith::AndIOp>(loc,
                builder.create<mlir::arith::AndIOp>(loc, ihGe0, ihLtH),
                builder.create<mlir::arith::AndIOp>(loc, iwGe0, iwLtW));

            // If in bounds, load input and filter, compute product
            auto ifOp = builder.create<mlir::scf::IfOp>(loc, mlir::TypeRange{elemType}, inBounds, /*withElse=*/true);

            // Then block: in bounds
            builder.setInsertionPointToStart(ifOp.thenBlock());
            // inIdx = ((n * iC + ic) * iH + ih) * iW + iw
            auto inIdx = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::MulIOp>(loc,
                    builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc,
                            builder.create<mlir::arith::AddIOp>(loc,
                                builder.create<mlir::arith::MulIOp>(loc, n, iCConst_idx), ic),
                            iHConst), ih),
                    iWConst), iw);
            auto inVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{inIdx});

            // filterIdx = ((oc * iC + ic) * kH + kh) * kW + kw
            auto fIdx = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::MulIOp>(loc,
                    builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc,
                            builder.create<mlir::arith::AddIOp>(loc,
                                builder.create<mlir::arith::MulIOp>(loc, oc, fIcConst), ic),
                            fKhConst), kh),
                    fKwConst), kw);
            auto fVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{fIdx});

            auto prod = builder.create<mlir::arith::MulFOp>(loc, inVal, fVal);
            auto newAcc = builder.create<mlir::arith::AddFOp>(loc, acc3, prod);
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{newAcc});

            // Else block: out of bounds, yield current accumulator
            builder.setInsertionPointToStart(ifOp.elseBlock());
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{acc3});

            // Close kw loop
            builder.setInsertionPointAfter(ifOp);
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{ifOp.getResult(0)});
            // Close kh loop
            builder.setInsertionPointAfter(kwLoop);
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{kwLoop.getResult(0)});
            // Close ic loop
            builder.setInsertionPointAfter(khLoop);
            builder.create<mlir::scf::YieldOp>(loc, mlir::SmallVector<mlir::Value,1>{khLoop.getResult(0)});

            // Store final accumulated value
            builder.setInsertionPointAfter(icLoop);
            auto finalOutIdx = builder.create<mlir::arith::AddIOp>(loc,
                builder.create<mlir::arith::MulIOp>(loc,
                    builder.create<mlir::arith::AddIOp>(loc,
                        builder.create<mlir::arith::MulIOp>(loc,
                            builder.create<mlir::arith::AddIOp>(loc,
                                builder.create<mlir::arith::MulIOp>(loc, n, ocConst2), oc),
                            oHConst2), oh),
                    oWConst2), ow);
            builder.create<mlir::memref::StoreOp>(loc, icLoop.getResult(0), outputMemrefs[0],
                mlir::SmallVector<mlir::Value,1>{finalOutIdx});

            builder.setInsertionPointAfter(owLoop);
            builder.setInsertionPointAfter(ohLoop);
            builder.setInsertionPointAfter(ocLoop);
            builder.setInsertionPointAfter(nLoop);
            break;
        }

        case sd::graph::TritonOpCategory::SHAPE_MANIPULATION: {
            // Reshape, transpose, permute, expand_dims, squeeze, flatten → identity copy or index remapping
            if (inputMemrefs.empty() || outputMemrefs.empty()) return failCompile("shape op needs input and output");
            int64_t nElems = outputLengths[0];

            if (lowerOp == "transpose" || lowerOp == "permute") {
                // Transpose with index remapping using iArgs as permutation
                // For now, do element-wise copy (flat 1D memrefs are already linearized)
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                auto nConst = builder.create<mlir::arith::ConstantIndexOp>(loc, nElems);

                if (!params.iArgs.empty() && !inputShapes.empty() && !params.outputShapes.empty()) {
                    // Full permutation with index remapping
                    auto& inShape = inputShapes[0];
                    auto& outShape = params.outputShapes.empty() ? inShape : params.outputShapes[0];
                    int rank = static_cast<int>(inShape.size());

                    // Precompute input strides
                    std::vector<int64_t> inStrides(rank, 1);
                    for (int r = rank - 2; r >= 0; r--) {
                        inStrides[r] = inStrides[r + 1] * inShape[r + 1];
                    }
                    // Precompute output strides
                    std::vector<int64_t> outStrides(rank, 1);
                    for (int r = rank - 2; r >= 0; r--) {
                        outStrides[r] = outStrides[r + 1] * outShape[r + 1];
                    }

                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nConst, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto outLinear = loop.getInductionVar();

                    // Decompose output linear index into multi-dim indices
                    // Then map through permutation to get input linear index
                    mlir::Value inLinear = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                    mlir::Value remaining = outLinear;
                    for (int d = 0; d < rank; d++) {
                        auto outStrideConst = builder.create<mlir::arith::ConstantIndexOp>(loc, outStrides[d]);
                        auto coord = builder.create<mlir::arith::DivUIOp>(loc, remaining, outStrideConst);
                        remaining = builder.create<mlir::arith::RemUIOp>(loc, remaining, outStrideConst);
                        // This output dim d corresponds to input dim perm[d]
                        int inDim = (d < static_cast<int>(params.iArgs.size())) ? static_cast<int>(params.iArgs[d]) : d;
                        auto inStrideConst = builder.create<mlir::arith::ConstantIndexOp>(loc, inStrides[inDim]);
                        auto contribution = builder.create<mlir::arith::MulIOp>(loc, coord, inStrideConst);
                        inLinear = builder.create<mlir::arith::AddIOp>(loc, inLinear, contribution);
                    }

                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{inLinear});
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{outLinear});
                    builder.setInsertionPointAfter(loop);
                } else {
                    // No explicit permutation: native transpose then REVERSES the axes, so the former
                    // identity-copy fallback was wrong for every rank >= 2 input.
                    return failCompile("transpose/permute without an explicit permutation");
                }
            } else {
                // reshape, expand_dims, squeeze, flatten → identity copy (same data, different view)
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                auto nConst = builder.create<mlir::arith::ConstantIndexOp>(loc, nElems);
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nConst, one);
                builder.setInsertionPointToStart(loop.getBody());
                auto iv = loop.getInductionVar();
                auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.setInsertionPointAfter(loop);
            }
            break;
        }

        case sd::graph::TritonOpCategory::DATA_MOVEMENT: {
            if (inputMemrefs.empty() || outputMemrefs.empty()) return failCompile("data movement needs input and output");

            if (gatherFamilyOp) {
                // Gather family (gather, embedding_lookup, gather_nd). Index
                // contract shared with the native CPU/CUDA helpers and the Vulkan
                // lowering: every index is clamped per axis into [0, dim - 1],
                // c = v < 0 ? 0 : (v >= dim ? dim - 1 : v); negative indices are
                // NOT wrapped. CompiledKernel::execute binds every operand as a
                // dense unit-stride view of buffer(), and the platform checks
                // prove C contiguity, so offsets use dense C-order strides.
                if (inputMemrefs.size() < 2 || inputShapes.size() < 2 || inputShapes[0].empty())
                    return failCompile("gather needs data (rank >= 1) + indices");
                const auto& dataShape = inputShapes[0];
                const int64_t dataRank = static_cast<int64_t>(dataShape.size());
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                auto outLen = builder.create<mlir::arith::ConstantIndexOp>(loc, outputLengths[0]);

                // Load index tensor element `position`, convert it to `index`
                // (FPToSI for float id tensors, sign-extending cast otherwise)
                // and clamp it into [0, dim - 1].
                auto loadClampedIndex = [&](mlir::Value position, int64_t dim) -> mlir::Value {
                    auto raw = builder.create<mlir::memref::LoadOp>(
                        loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{position});
                    mlir::Value asIndex;
                    if (indexIsFloat) {
                        auto asI64 = builder.create<mlir::arith::FPToSIOp>(loc, builder.getI64Type(), raw);
                        asIndex = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), asI64);
                    } else {
                        asIndex = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), raw);
                    }
                    auto lowest = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                    auto highest = builder.create<mlir::arith::ConstantIndexOp>(loc, dim - 1);
                    auto below = builder.create<mlir::arith::CmpIOp>(
                        loc, mlir::arith::CmpIPredicate::slt, asIndex, lowest);
                    mlir::Value clamped = builder.create<mlir::arith::SelectOp>(loc, below, lowest, asIndex);
                    auto above = builder.create<mlir::arith::CmpIOp>(
                        loc, mlir::arith::CmpIPredicate::sgt, clamped, highest);
                    return builder.create<mlir::arith::SelectOp>(loc, above, highest, clamped);
                };

                if (lowerOp == "gather_nd") {
                    // out[t, k] = data[clamp(idx[t, 0]), ..., clamp(idx[t, depth-1]), k]
                    const auto& idxShape = inputShapes[1];
                    if (idxShape.empty()) return failCompile("gather_nd needs rank >= 1 indices");
                    const int64_t depth = idxShape.back();
                    if (depth < 0 || depth > dataRank) return failCompile("gather_nd index depth out of range");
                    bool emptyIndexedDim = false;
                    for (int64_t d = 0; d < depth; d++) emptyIndexedDim |= dataShape[d] <= 0;
                    if (emptyIndexedDim) return failCompile("gather_nd over an empty dimension");
                    int64_t inner = 1;
                    for (int64_t d = depth; d < dataRank; d++) inner *= dataShape[d];
                    if (inner <= 0) return failCompile("gather_nd empty slice");
                    std::vector<int64_t> dataStrides(dataRank, 1);
                    for (int64_t d = dataRank - 2; d >= 0; d--) dataStrides[d] = dataStrides[d + 1] * dataShape[d + 1];

                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto iv = loop.getInductionVar();
                    auto innerConst = builder.create<mlir::arith::ConstantIndexOp>(loc, inner);
                    auto depthConst = builder.create<mlir::arith::ConstantIndexOp>(loc, depth);
                    auto tuple = builder.create<mlir::arith::DivUIOp>(loc, iv, innerConst);
                    mlir::Value src = builder.create<mlir::arith::RemUIOp>(loc, iv, innerConst);
                    auto tupleBase = builder.create<mlir::arith::MulIOp>(loc, tuple, depthConst);
                    for (int64_t d = 0; d < depth; d++) {
                        auto dConst = builder.create<mlir::arith::ConstantIndexOp>(loc, d);
                        auto position = builder.create<mlir::arith::AddIOp>(loc, tupleBase, dConst);
                        auto coord = loadClampedIndex(position, dataShape[d]);
                        auto strideConst = builder.create<mlir::arith::ConstantIndexOp>(loc, dataStrides[d]);
                        auto contribution = builder.create<mlir::arith::MulIOp>(loc, coord, strideConst);
                        src = builder.create<mlir::arith::AddIOp>(loc, src, contribution);
                    }
                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{src});
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                    builder.setInsertionPointAfter(loop);
                } else {
                    // gather / embedding_lookup along `axis`:
                    // out[o, j, k] = data[o, clamp(idx[j]), k]. embedding_lookup
                    // always gathers rows (axis 0); its IArg is the partition
                    // mode, not an axis. gather takes the axis from IArg 0.
                    int64_t axis = 0;
                    if (lowerOp == "gather" && !params.iArgs.empty()) axis = params.iArgs[0];
                    if (axis < 0) axis += dataRank;
                    if (axis < 0 || axis >= dataRank) return failCompile("gather axis out of range");
                    const int64_t axisDim = dataShape[axis];
                    int64_t inner = 1;
                    for (int64_t d = axis + 1; d < dataRank; d++) inner *= dataShape[d];
                    const int64_t numIds = inputLengths[1];
                    if (axisDim <= 0 || inner <= 0 || numIds <= 0) return failCompile("gather over an empty extent");

                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto iv = loop.getInductionVar();
                    auto blockConst = builder.create<mlir::arith::ConstantIndexOp>(loc, numIds * inner);
                    auto innerConst = builder.create<mlir::arith::ConstantIndexOp>(loc, inner);
                    auto axisConst = builder.create<mlir::arith::ConstantIndexOp>(loc, axisDim);
                    auto outer = builder.create<mlir::arith::DivUIOp>(loc, iv, blockConst);
                    auto rem = builder.create<mlir::arith::RemUIOp>(loc, iv, blockConst);
                    auto idPos = builder.create<mlir::arith::DivUIOp>(loc, rem, innerConst);
                    auto k = builder.create<mlir::arith::RemUIOp>(loc, rem, innerConst);
                    auto row = loadClampedIndex(idPos, axisDim);
                    auto outerRows = builder.create<mlir::arith::MulIOp>(loc, outer, axisConst);
                    auto srcRow = builder.create<mlir::arith::AddIOp>(loc, outerRows, row);
                    auto srcBase = builder.create<mlir::arith::MulIOp>(loc, srcRow, innerConst);
                    auto src = builder.create<mlir::arith::AddIOp>(loc, srcBase, k);
                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{src});
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                    builder.setInsertionPointAfter(loop);
                }

            } else if (lowerOp == "concat") {
                // Concat: sequential copy from each input
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                mlir::Value offset = zero;
                for (size_t i = 0; i < inputMemrefs.size(); i++) {
                    auto inLen = builder.create<mlir::arith::ConstantIndexOp>(loc, inputLengths[i]);
                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, inLen, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto iv = loop.getInductionVar();
                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[i], mlir::SmallVector<mlir::Value,1>{iv});
                    auto outIdx = builder.create<mlir::arith::AddIOp>(loc, iv, offset);
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{outIdx});
                    builder.setInsertionPointAfter(loop);
                    offset = builder.create<mlir::arith::AddIOp>(loc, offset, inLen);
                }

            } else if (lowerOp == "tile") {
                // Tile: repeat input to fill output
                if (inputMemrefs.empty()) return failCompile("tile needs an input");
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                auto outLen = builder.create<mlir::arith::ConstantIndexOp>(loc, outputLengths[0]);
                auto inLen = builder.create<mlir::arith::ConstantIndexOp>(loc, inputLengths[0]);
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                auto iv = loop.getInductionVar();
                auto srcIdx = builder.create<mlir::arith::RemUIOp>(loc, iv, inLen);
                auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{srcIdx});
                builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.setInsertionPointAfter(loop);

            } else if (lowerOp == "split" || lowerOp == "split_v" || lowerOp == "unstack") {
                // Split/unstack: copy chunks of input to each output
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                int64_t srcOffset = 0;
                for (int o = 0; o < numOutputs; o++) {
                    auto chunkLen = builder.create<mlir::arith::ConstantIndexOp>(loc, outputLengths[o]);
                    auto srcOff = builder.create<mlir::arith::ConstantIndexOp>(loc, srcOffset);
                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, chunkLen, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto iv = loop.getInductionVar();
                    auto srcIdx = builder.create<mlir::arith::AddIOp>(loc, iv, srcOff);
                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{srcIdx});
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[o], mlir::SmallVector<mlir::Value,1>{iv});
                    builder.setInsertionPointAfter(loop);
                    srcOffset += outputLengths[o];
                }

            } else if (lowerOp == "stack") {
                // Stack: interleave copies from each input into output
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                int64_t dstOffset = 0;
                for (size_t i = 0; i < inputMemrefs.size(); i++) {
                    auto inLen = builder.create<mlir::arith::ConstantIndexOp>(loc, inputLengths[i]);
                    auto dstOff = builder.create<mlir::arith::ConstantIndexOp>(loc, dstOffset);
                    auto loop = builder.create<mlir::scf::ForOp>(loc, zero, inLen, one);
                    builder.setInsertionPointToStart(loop.getBody());
                    auto iv = loop.getInductionVar();
                    auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[i], mlir::SmallVector<mlir::Value,1>{iv});
                    auto dstIdx = builder.create<mlir::arith::AddIOp>(loc, iv, dstOff);
                    builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{dstIdx});
                    builder.setInsertionPointAfter(loop);
                    dstOffset += inputLengths[i];
                }

            } else if (lowerOp == "strided_slice" || lowerOp == "slice") {
                // Slice: copy a contiguous sub-range from input to output
                // begin from iArgs[0], output length from outputLengths[0]
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                int64_t begin = params.iArgs.size() > 0 ? params.iArgs[0] : 0;
                auto beginConst = builder.create<mlir::arith::ConstantIndexOp>(loc, begin);
                auto outLen = builder.create<mlir::arith::ConstantIndexOp>(loc, outputLengths[0]);
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                auto iv = loop.getInductionVar();
                auto srcIdx = builder.create<mlir::arith::AddIOp>(loc, iv, beginConst);
                auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{srcIdx});
                builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.setInsertionPointAfter(loop);

            } else if (lowerOp == "scatter_nd" || lowerOp == "scatter_nd_update" || lowerOp == "scatter_nd_add" ||
                       lowerOp == "scatter_nd_sub" || lowerOp == "top_k" || lowerOp == "in_top_k") {
                // No flat-loop lowering here honours these ops' cross-backend contracts
                // (helpers/cpu/scatter.cpp scatterND: depth-D index tuples, duplicates accumulate
                // or last-row-wins, out-of-range rows skipped; helpers/top_k.h topKRanksBefore:
                // NaN first, ties by lower index, sorted/unsorted). The generic copy fallback
                // below would silently produce wrong outputs, so compilation fails instead and
                // the native helper runs.
                llvm::errs() << "MLIREngine::createModuleForOp(params): no lowering for '" << opName
                             << "' (native helper owns its contract)\n";
                module.erase();
                return mlir::OwningOpRef<mlir::ModuleOp>();

            } else if (lowerOp == "scatter_update") {
                // Scatter: copy data to output, then scatter updates at indices
                if (inputMemrefs.size() < 3) return failCompile("scatter_update needs data, indices, updates");
                auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
                auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
                // First copy data to output
                auto dataLen = builder.create<mlir::arith::ConstantIndexOp>(loc, inputLengths[0]);
                auto copyLoop = builder.create<mlir::scf::ForOp>(loc, zero, dataLen, one);
                builder.setInsertionPointToStart(copyLoop.getBody());
                auto iv = copyLoop.getInductionVar();
                auto val = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.setInsertionPointAfter(copyLoop);

                // Then scatter updates
                auto updateLen = builder.create<mlir::arith::ConstantIndexOp>(loc, inputLengths[2]);
                auto scatterLoop = builder.create<mlir::scf::ForOp>(loc, zero, updateLen, one);
                builder.setInsertionPointToStart(scatterLoop.getBody());
                auto si = scatterLoop.getInductionVar();
                // Input 1 is typed with the index dtype (indexElemType above),
                // so the conversion follows the index type, not the data type.
                auto idxVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{si});
                mlir::Value idx;
                if (indexIsFloat) {
                    auto idxI64 = builder.create<mlir::arith::FPToSIOp>(loc, builder.getI64Type(), idxVal);
                    idx = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), idxI64);
                } else {
                    idx = builder.create<mlir::arith::IndexCastOp>(loc, builder.getIndexType(), idxVal);
                }
                // Gather-family clamp into [0, outputLength - 1]: a bad index
                // never stores outside the output memref.
                auto lastOut = builder.create<mlir::arith::ConstantIndexOp>(
                    loc, outputLengths[0] > 0 ? outputLengths[0] - 1 : 0);
                idx = builder.create<mlir::arith::MinSIOp>(loc, idx, lastOut);
                idx = builder.create<mlir::arith::MaxSIOp>(loc, idx, zero);
                auto updateVal = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[2], mlir::SmallVector<mlir::Value,1>{si});
                builder.create<mlir::memref::StoreOp>(loc, updateVal, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{idx});
                builder.setInsertionPointAfter(scatterLoop);

            } else {
                // No lowering: the former generic copy fallback silently copied input 0 for every
                // unlisted data-movement op (reverse, pad, mirror_pad, ...).
                return failCompile("no data-movement lowering");
            }
            break;
        }

        case sd::graph::TritonOpCategory::CONSTANT_GENERATION: {
            // zeros_like, ones_like, range, fill (float element types only: the constants below are
            // float attributes).
            if (outputMemrefs.empty() || !isFloatType) return failCompile("constant generation needs a float output");
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto outLen = builder.create<mlir::arith::ConstantIndexOp>(loc, outputLengths[0]);

            if (lowerOp == "zeros_like" || lowerOp == "zeroslike" || lowerOp == "zeros_as") {
                auto zeroF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 0.0));
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                builder.create<mlir::memref::StoreOp>(loc, zeroF, outputMemrefs[0],
                    mlir::SmallVector<mlir::Value,1>{loop.getInductionVar()});
                builder.setInsertionPointAfter(loop);

            } else if (lowerOp == "ones_like" || lowerOp == "oneslike" || lowerOp == "ones_as") {
                auto oneF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, 1.0));
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                builder.create<mlir::memref::StoreOp>(loc, oneF, outputMemrefs[0],
                    mlir::SmallVector<mlir::Value,1>{loop.getInductionVar()});
                builder.setInsertionPointAfter(loop);

            } else if (lowerOp == "range") {
                // range(start, stop, step) from tArgs
                double start = params.tArgs.size() > 0 ? params.tArgs[0] : 0.0;
                double step = params.tArgs.size() > 2 ? params.tArgs[2] : 1.0;
                auto startF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, start));
                auto stepF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, step));
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                auto iv = loop.getInductionVar();
                auto ivIdx = builder.create<mlir::arith::IndexCastOp>(loc, builder.getI64Type(), iv);
                auto ivF = builder.create<mlir::arith::SIToFPOp>(loc, elemType, ivIdx);
                auto val = builder.create<mlir::arith::AddFOp>(loc, startF,
                    builder.create<mlir::arith::MulFOp>(loc, ivF, stepF));
                builder.create<mlir::memref::StoreOp>(loc, val, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
                builder.setInsertionPointAfter(loop);

            } else if (lowerOp == "create" || lowerOp == "set_scalar") {
                // Fill with a constant value from tArgs
                double fillVal = params.tArgs.size() > 0 ? params.tArgs[0] : 0.0;
                auto fillF = builder.create<mlir::arith::ConstantOp>(loc, builder.getFloatAttr(elemType, fillVal));
                auto loop = builder.create<mlir::scf::ForOp>(loc, zero, outLen, one);
                builder.setInsertionPointToStart(loop.getBody());
                builder.create<mlir::memref::StoreOp>(loc, fillF, outputMemrefs[0],
                    mlir::SmallVector<mlir::Value,1>{loop.getInductionVar()});
                builder.setInsertionPointAfter(loop);

            } else {
                // No lowering: the former zero-fill default wrote zeros for every unlisted op
                // (shape_of, fill with a tensor value, linspace, eye, ...).
                return failCompile("no constant-generation lowering");
            }
            break;
        }

        case sd::graph::TritonOpCategory::LOGICAL: {
            // boolean_and, boolean_or, boolean_not, boolean_xor over sd BOOL storage (i8 0/1 in and
            // out; the output memref shares input 0's i8 type). Any other dtype fails: the former
            // float-constant lowering was invalid IR for i8 and mistyped BOOL buffers as f32.
            const mlir::Type i8Type = mlir::IntegerType::get(_context.get(), 8);
            if (inputMemrefs.empty() || outputMemrefs.empty() || elemType != i8Type)
                return failCompile("logical ops need BOOL operands");
            const bool isNot = lowerOp == "boolean_not" || lowerOp == "bool_not" || lowerOp == "logical_not";
            const bool isAnd = lowerOp == "boolean_and" || lowerOp == "logical_and";
            const bool isOr = lowerOp == "boolean_or" || lowerOp == "logical_or";
            const bool isXor = lowerOp == "boolean_xor" || lowerOp == "logical_xor";
            if (!isNot && !isAnd && !isOr && !isXor) return failCompile("no logical lowering");
            if (!isNot && inputMemrefs.size() < 2) return failCompile("binary logical op needs two operands");
            for (size_t i = 1; i < inputTypes.size(); i++) {
                if (mlirElementTypeFor(_context.get(), inputTypes[i]) != i8Type)
                    return failCompile("logical ops need BOOL operands");
            }
            auto zero = builder.create<mlir::arith::ConstantIndexOp>(loc, 0);
            auto one = builder.create<mlir::arith::ConstantIndexOp>(loc, 1);
            auto zeroB = builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(i8Type, 0));
            auto loop = builder.create<mlir::scf::ForOp>(loc, zero, nElements, one);
            builder.setInsertionPointToStart(loop.getBody());
            auto iv = loop.getInductionVar();
            auto lhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            mlir::Value boolResult;
            if (isNot) {
                boolResult = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, lhs, zeroB);
            } else {
                auto rhs = builder.create<mlir::memref::LoadOp>(loc, inputMemrefs[1], mlir::SmallVector<mlir::Value,1>{iv});
                auto lhsBool = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, lhs, zeroB);
                auto rhsBool = builder.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, rhs, zeroB);
                if (isAnd) boolResult = builder.create<mlir::arith::AndIOp>(loc, lhsBool, rhsBool);
                else if (isOr) boolResult = builder.create<mlir::arith::OrIOp>(loc, lhsBool, rhsBool);
                else boolResult = builder.create<mlir::arith::XOrIOp>(loc, lhsBool, rhsBool);
            }
            auto result = builder.create<mlir::arith::ExtUIOp>(loc, i8Type, boolResult);
            builder.create<mlir::memref::StoreOp>(loc, result, outputMemrefs[0], mlir::SmallVector<mlir::Value,1>{iv});
            builder.setInsertionPointAfter(loop);
            break;
        }

        default: {
            return failCompile("unsupported op category " + std::to_string(static_cast<int>(category)));
        }
    }

    // Add return
    builder.create<mlir::func::ReturnOp>(loc);
    return module;
}

} // namespace mlir_runtime
} // namespace sd

#else // !HAVE_MLIR

// Stub implementation when MLIR is not available
namespace sd {
namespace mlir_runtime {

CompiledKernel::CompiledKernel(std::unique_ptr<mlir::ExecutionEngine>,
                               const std::string&) {}
CompiledKernel::~CompiledKernel() = default;
CompiledKernel::CompiledKernel(CompiledKernel&&) noexcept = default;
CompiledKernel& CompiledKernel::operator=(CompiledKernel&&) noexcept = default;

bool CompiledKernel::execute(const std::vector<NDArray*>&,
                             const std::vector<NDArray*>&) {
    return false;
}

MLIREngine& MLIREngine::getInstance() {
    static MLIREngine* instance = nullptr;
    static std::once_flag initFlag;
    std::call_once(initFlag, []() {
        instance = new MLIREngine();
    });
    return *instance;
}

MLIREngine::MLIREngine() = default;
MLIREngine::~MLIREngine() = default;

bool MLIREngine::initialize() { return false; }

std::shared_ptr<CompiledKernel> MLIREngine::compile(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MLIRCompileOptions&) {
    return nullptr;
}

std::shared_ptr<CompiledKernel> MLIREngine::compile(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MlirOpParams&,
    const MLIRCompileOptions&) {
    return nullptr;
}

std::shared_ptr<CompiledKernel> MLIREngine::compileModule(
    mlir::OwningOpRef<mlir::ModuleOp>,
    const std::string&,
    const MLIRCompileOptions&) {
    return nullptr;
}

std::shared_ptr<CompiledKernel> MLIREngine::getOrCompile(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MLIRCompileOptions&) {
    return nullptr;
}

std::shared_ptr<CompiledKernel> MLIREngine::getOrCompile(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MlirOpParams&,
    const MLIRCompileOptions&) {
    return nullptr;
}

void MLIREngine::clearCache() {}
size_t MLIREngine::getCacheSize() const { return 0; }
void MLIREngine::setDefaultOptions(const MLIRCompileOptions&) {}

bool MLIREngine::compileToObjectFile(mlir::OwningOpRef<mlir::ModuleOp>,
                                      const std::string&, const std::string&,
                                      const MLIRCompileOptions&) { return false; }

std::string MLIREngine::getTargetTriple(AOTTarget) { return ""; }
bool MLIREngine::isArmHost() { return false; }
MLIRCompileOptions MLIREngine::getArmAndroidDefaults() { return MLIRCompileOptions(); }

void MLIREngine::buildCPUPipeline(mlir::PassManager&, const MLIRCompileOptions&) {}
void MLIREngine::buildARMCPUPipeline(mlir::PassManager&, const MLIRCompileOptions&) {}
void MLIREngine::buildGPUPipeline(mlir::PassManager&, const MLIRCompileOptions&) {}
void MLIREngine::buildVulkanPipeline(mlir::PassManager&, const MLIRCompileOptions&) {}

std::string MLIREngine::generateCacheKey(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MLIRCompileOptions&) {
    return "";
}

mlir::OwningOpRef<mlir::ModuleOp> MLIREngine::createModuleForOp(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&) {
    return mlir::OwningOpRef<mlir::ModuleOp>();
}

mlir::OwningOpRef<mlir::ModuleOp> MLIREngine::createModuleForOp(
    const std::string&,
    const std::vector<std::vector<int64_t>>&,
    const std::vector<int>&,
    const MlirOpParams&) {
    return mlir::OwningOpRef<mlir::ModuleOp>();
}

} // namespace mlir_runtime
} // namespace sd

#endif // HAVE_MLIR
