/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/SpirvModuleCompiler.h>

#include <graph/MlirContextSetup.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Target/SPIRV/Serialization.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/Vector/IR/VectorOps.h>
#include <mlir/Dialect/SPIRV/Transforms/Passes.h>
#include <mlir/Dialect/GPU/Transforms/Passes.h>
#include <mlir/Transforms/Passes.h>
#ifdef SD_MLIR_HAS_GPU_TO_SPIRV_PASS_HEADER
#include <mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h>
#elif defined(SD_MLIR_HAS_GPU_TO_SPIRV_LEGACY_HEADER)
#include <mlir/Conversion/GPUToSPIRV/GPUToSPIRV.h>
#endif
#ifdef SD_MLIR_HAS_MATH_TO_SPIRV_PASS_HEADER
#include <mlir/Conversion/MathToSPIRV/MathToSPIRVPass.h>
#define SD_KERNELSPEC_HAS_MATH_TO_SPIRV 1
#elif defined(SD_MLIR_HAS_MATH_TO_SPIRV_LEGACY_HEADER)
#include <mlir/Conversion/MathToSPIRV/MathToSPIRV.h>
#define SD_KERNELSPEC_HAS_MATH_TO_SPIRV 1
#endif
#ifdef SD_MLIR_HAS_MATH_DIALECT
#include <mlir/Dialect/Math/IR/Math.h>
#endif
#include <mlir/Conversion/ArithToSPIRV/ArithToSPIRV.h>
#include <mlir/Conversion/FuncToSPIRV/FuncToSPIRV.h>
#include <mlir/Conversion/SCFToSPIRV/SCFToSPIRV.h>
#include <mlir/Conversion/VectorToSPIRV/VectorToSPIRV.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Dialect/SPIRV/IR/TargetAndABI.h>
#include <mlir/Dialect/SPIRV/Transforms/SPIRVConversion.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Transforms/DialectConversion.h>

#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/Twine.h>
#include <llvm/Support/raw_ostream.h>

#include <memory>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {

// A function a kernel calls, lowered next to the kernel. Upstream GPUToSPIRV (GPUToSPIRVPass.cpp) lowers gpu.func
// kernels and func.call / func.return, but it has no func.func pattern: populateBuiltinFuncToSPIRVPatterns is not in
// its set, and GPUFuncOpConversion refuses a non-kernel gpu.func (GPUToSPIRV.cpp:314). Outlining clones every symbol
// a kernel references into its gpu.module (KernelOutlining.cpp), so a callee there fails to legalize. A callee is,
// for one, the module's shared soft-float arm of VulkanSubnormalArithmeticPass (VulkanSoftFloat64.cpp,
// SoftArmFunctions). This pass lowers every func.func of a gpu.module to spirv.func with the type conversion and
// patterns GPUToSPIRV applies to a kernel body, then rewrites each call of one to spirv.FunctionCall, since func.call's
// verifier requires a func.func callee. GPUToSPIRV then carries both into the spirv.module as already-legal
// operations. A gpu.module with no func.func is untouched.
class KernelCalleeToSpirvPass final
    : public mlir::PassWrapper<KernelCalleeToSpirvPass, mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(KernelCalleeToSpirvPass)

  explicit KernelCalleeToSpirvPass(bool use64BitIndex) : use64BitIndex_(use64BitIndex) {}

  llvm::StringRef getArgument() const override { return "sd-kernel-callee-to-spirv"; }
  llvm::StringRef getDescription() const override {
    return "Lower the func.func callees of each gpu.module to spirv.func and their calls to spirv.FunctionCall";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registry.insert<mlir::spirv::SPIRVDialect>();
  }

  void runOnOperation() override {
    bool valid = true;
    getOperation().walk([&](mlir::gpu::GPUModuleOp gpuModule) {
      if (!valid) return;
      llvm::SmallVector<mlir::Operation*, 8> callees;
      for (mlir::func::FuncOp callee : gpuModule.getOps<mlir::func::FuncOp>()) callees.push_back(callee);
      if (callees.empty()) return;

      const mlir::spirv::TargetEnvAttr targetAttr = mlir::spirv::lookupTargetEnvOrDefault(gpuModule);
      std::unique_ptr<mlir::SPIRVConversionTarget> target = mlir::SPIRVConversionTarget::get(targetAttr);
      mlir::SPIRVConversionOptions options;
      options.use64bitIndex = use64BitIndex_;
      mlir::SPIRVTypeConverter typeConverter(targetAttr, options);
      mlir::RewritePatternSet patterns(&getContext());
      mlir::ScfToSPIRVContext scfContext;
      mlir::populateSCFToSPIRVPatterns(typeConverter, scfContext, patterns);
      mlir::arith::populateArithToSPIRVPatterns(typeConverter, patterns);
      // A callee's 64-bit integers on a target without Int64 are (low, high) vector<2xi32> word pairs
      // (VulkanWideIntegerPass), extracted and rebuilt with vector ops, as in a kernel body GPUToSPIRV lowers.
      mlir::populateVectorToSPIRVPatterns(typeConverter, patterns);
      mlir::populateFuncToSPIRVPatterns(typeConverter, patterns);
      mlir::populateBuiltinFuncToSPIRVPatterns(typeConverter, patterns);
      if (mlir::failed(mlir::applyFullConversion(callees, *target, std::move(patterns)))) {
        valid = false;
        return;
      }

      // Mark cold SoftFloat32/64 gradual-underflow helper callees DontInline so GPU
      // SPIR-V compilers do not inline 150-400 instruction software-float bodies into
      // every guarded hot arithmetic site (preserves bit-exact execution, cuts register
      // pressure/spilling and shader compilation time).
      for (mlir::spirv::FuncOp sf : gpuModule.getOps<mlir::spirv::FuncOp>()) {
        if (sf.getSymName().starts_with("__sd_subnormal_") || sf.getSymName().starts_with("__sd_softf64_")) {
          sf.setFunctionControl(mlir::spirv::FunctionControl::DontInline);
        }
      }

      llvm::SmallVector<mlir::func::CallOp, 16> calls;
      gpuModule.walk([&](mlir::func::CallOp call) { calls.push_back(call); });
      for (mlir::func::CallOp call : calls) {
        if (!mlir::SymbolTable::lookupNearestSymbolFrom<mlir::spirv::FuncOp>(call, call.getCalleeAttr())) {
          call.emitOpError("calls a symbol that is not a function of its gpu.module");
          valid = false;
          return;
        }
        if (call.getNumResults() > 1) {
          call.emitOpError("returns more than one value: a SPIR-V function returns at most one");
          valid = false;
          return;
        }
        mlir::OpBuilder builder(call);
        const mlir::Type returnType = call.getNumResults() == 1 ? call.getResult(0).getType() : mlir::Type();
        auto lowered = builder.create<mlir::spirv::FunctionCallOp>(call.getLoc(), returnType, call.getCalleeAttr(),
                                                                   mlir::ValueRange(call.getOperands()));
        call.replaceAllUsesWith(lowered->getResults());
        call.erase();
      }
    });
    if (!valid) signalPassFailure();
  }

 private:
  bool use64BitIndex_;
};

const mlir::DialectRegistry& sharedSpirvDialectRegistry() {
  static const mlir::DialectRegistry registry = [] {
    mlir::DialectRegistry r;
    sd::graph::registerSharedMlirExtensions(r);
    return r;
  }();
  return registry;
}

}  // namespace

SpirvModuleCompiler::SpirvModuleCompiler(const std::string& mlirModuleText) {
  try {
    // Threading::DISABLED matches MlirContextSetup::newSharedMlirContext: each lowering runs on one worker thread
    // and spawning/destroying an LLVM thread pool per shader adds heavy scheduling and allocator overhead.
    context_ = new mlir::MLIRContext(sharedSpirvDialectRegistry(), mlir::MLIRContext::Threading::DISABLED);
    context_->loadDialect<mlir::linalg::LinalgDialect>();
    context_->loadDialect<mlir::arith::ArithDialect>();
    context_->loadDialect<mlir::memref::MemRefDialect>();
    context_->loadDialect<mlir::scf::SCFDialect>();
    context_->loadDialect<mlir::func::FuncDialect>();
    context_->loadDialect<mlir::gpu::GPUDialect>();
    context_->loadDialect<mlir::spirv::SPIRVDialect>();
    context_->loadDialect<mlir::vector::VectorDialect>();
#ifdef SD_MLIR_HAS_MATH_DIALECT
    context_->loadDialect<mlir::math::MathDialect>();
#endif

    diagnosticHandler_ = new mlir::ScopedDiagnosticHandler(
        context_, [this](mlir::Diagnostic& diagnostic) {
          llvm::raw_string_ostream os(diagnostics_);
          if (!diagnostics_.empty()) os << "; ";
          os << diagnostic.getLocation() << ": " << diagnostic.str();
          for (const mlir::Diagnostic& note : diagnostic.getNotes())
            os << " (note: " << note.str() << ")";
          os.flush();
          return mlir::success();
        });
    module_ = mlir::parseSourceString<mlir::ModuleOp>(mlirModuleText, context_);
  } catch (...) {
    module_ = nullptr;
    delete diagnosticHandler_;
    diagnosticHandler_ = nullptr;
    delete context_;
    context_ = nullptr;
    throw;
  }
}

SpirvModuleCompiler::~SpirvModuleCompiler() {
  // Erase the module while its context is still alive; unregister diagnostics
  // before destroying that context.
  module_ = nullptr;
  delete diagnosticHandler_;
  diagnosticHandler_ = nullptr;
  delete context_;
  context_ = nullptr;
}

bool SpirvModuleCompiler::setTargetProfile(const SpirvTargetProfile& profile) {
  if (!module_) return false;
  module_.get()->setAttr(mlir::spirv::getTargetEnvAttrName(),
                         buildSpirvTargetEnv(*context_, profile));
  return true;
}

void SpirvModuleCompiler::addGpuOutliningPasses(mlir::PassManager& passes) {
  passes.addPass(mlir::createGpuLaunchSinkIndexComputationsPass());
  passes.addPass(mlir::createGpuKernelOutliningPass());
}

bool SpirvModuleCompiler::addGpuToSpirvPasses(
    mlir::PassManager& passes, bool use64BitIndex,
    const std::function<void(const std::string&)>& reportFailure) {
#ifdef SD_KERNELSPEC_HAS_MATH_TO_SPIRV
  passes.addPass(mlir::createConvertMathToSPIRVPass());
#endif
  passes.addPass(std::make_unique<KernelCalleeToSpirvPass>(use64BitIndex));
  auto conversion = mlir::createConvertGPUToSPIRVPass(/*mapMemorySpace=*/true);
  if (use64BitIndex &&
      mlir::failed(conversion->initializeOptions(
          "use-64bit-index=true", [&](const llvm::Twine& message) {
            if (reportFailure) reportFailure(message.str());
            return mlir::failure();
          })))
    return false;
  passes.addPass(std::move(conversion));
  return true;
}

void SpirvModuleCompiler::addSpirvLowerAbiPass(mlir::PassManager& passes) {
  passes.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVLowerABIAttributesPass());
}

void SpirvModuleCompiler::addSpirvUpdateVcePass(mlir::PassManager& passes) {
  passes.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVUpdateVCEPass());
}

void SpirvModuleCompiler::addSpirvAbiPasses(mlir::PassManager& passes) {
  addSpirvLowerAbiPass(passes);
  addSpirvUpdateVcePass(passes);
}

bool SpirvModuleCompiler::serialize(mlir::spirv::ModuleOp module,
                                    std::vector<uint32_t>& bytecode) {
  if (!module) return false;
  llvm::SmallVector<uint32_t> binary;
  if (mlir::failed(mlir::spirv::serialize(module, binary))) return false;
  bytecode.assign(binary.begin(), binary.end());
  return !bytecode.empty();
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
