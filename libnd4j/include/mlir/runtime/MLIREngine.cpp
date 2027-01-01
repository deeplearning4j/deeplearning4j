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

#include <config.h>
#include "MLIREngine.h"
#include <graph/FusedKernelAbi.h>
#include <graph/KernelArtifactLayouts.h>
#include <graph/KernelArtifactStore.h>
#include <graph/cpu/MlirParallelRuntime.h>
#include <graph/gpu/JitArtifactDiskCache.h>
#include <graph/DspDiagnostics.h>
#include <array/NDArray.h>
#include <system/Environment.h>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstdio>

#if defined(HAVE_MLIR) && HAVE_MLIR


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
#include <mlir/passes/BFloat16Storage.h>

// External interface models. The core dialects only *promise* these interfaces; the
// implementations are attached through the one shared libnd4j registry setup.
#include <graph/MlirContextSetup.h>
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"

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
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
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
#include "mlir/Pass/PassInstrumentation.h"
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
#endif

// SPIR-V / Vulkan support (for ARM mobile GPU targets)
#ifdef SD_MLIR_HAS_SPIRV_DIALECT
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#endif
#ifdef SD_MLIR_HAS_SPIRV_OPS
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#endif
// LLVM 22's generated conversion API declares the conversion passes in one header.
#if LLVM_VERSION_MAJOR >= 22
#include "mlir/Conversion/Passes.h"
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
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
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
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"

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
        case AOTTarget::WASM32:
            return "wasm32-unknown-unknown";
        case AOTTarget::WASM64:
            return "wasm64-unknown-unknown";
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

MLIRCompileOptions MLIREngine::getWebAssemblyDefaults(bool wasm64) {
    MLIRCompileOptions opts;
    opts.aotMode = true;
    opts.aotTarget = wasm64 ? AOTTarget::WASM64 : AOTTarget::WASM32;
    opts.enableArmNeon = false;
    opts.enableArmSVE = false;
    opts.enableArmSME = false;
    opts.enableX86Vector = false;
    opts.enableAMX = false;
    opts.enableVectorization = true;
    opts.enableParallelization = false;
    opts.optLevel = 2;
    opts.tileSize = 16;
    return opts;
}

namespace {
// Legacy wrapper for backward compatibility in pipeline code
bool isArmHostCompilationTarget() {
    return MLIREngine::isArmHost();
}

// LLVM's TargetRegistry is process-global and empty until registered. Both the MLIREngine
// constructor and createStrictFusionEngine below need it, and createStrictFusionEngine is also
// reached without any MLIREngine (TritonCpuTarget's ttir->llir pipeline), so registration is done
// once here for every caller rather than only as a side effect of MLIREngine::getInstance().
// Native target for the JIT; every other target for AOT cross-compilation.
void ensureLlvmTargetsRegistered() {
    static std::once_flag registered;
    std::call_once(registered, []() {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        llvm::InitializeAllTargets();
        llvm::InitializeAllTargetMCs();
        llvm::InitializeAllAsmPrinters();
        llvm::InitializeAllAsmParsers();
    });
}

// The dialect-to-LLVM-IR translations ExecutionEngine::create needs on `context`. They are per
// context, and a module handed to createStrictFusionEngine may live in one MLIREngine never built
// (TritonCpuTarget's TTIR context), so the engine registers them on the module's own context;
// MLIREngine::initialize registers them on its own. translateModuleToLLVMIR walks the
// builtin.module itself through the dialect-translation interface, so the builtin dialect needs its
// translation registered alongside llvm's. Registering an interface a context already has is a no-op.
void registerLlvmIrTranslations(mlir::MLIRContext& context) {
    mlir::registerBuiltinDialectTranslation(context);
    mlir::registerLLVMDialectTranslation(context);
#ifdef SD_MLIR_HAS_X86VECTOR_TRANSLATION
    mlir::registerX86VectorDialectTranslation(context);
#endif
#ifdef SD_MLIR_HAS_ARMNEON_TRANSLATION
    mlir::registerArmNeonDialectTranslation(context);
#endif
#ifdef SD_MLIR_HAS_ARMSVE_TRANSLATION
    mlir::registerArmSVEDialectTranslation(context);
#endif
#ifdef SD_MLIR_HAS_ARMSME_TRANSLATION
    mlir::registerArmSMEDialectTranslation(context);
#endif
#ifdef SD_MLIR_HAS_AMX_TRANSLATION
    mlir::registerAMXDialectTranslation(context);
#endif
}

// The host JIT target machine with FP-op fusion pinned to Strict: the code generator never fuses an
// fmul/fadd pair (nor an llvm.fmuladd) into a fused multiply-add, whatever the target's default
// (AArch64 and x86 FMA hosts would otherwise be free to contract under Fast). The only fused
// multiply-adds in a kernel are therefore the explicit math.fma / llvm.fma ops an IR builder emits
// -- CpuIRBuilder emits them exactly where the eager build contracts (see its FMA notes) -- and no
// arith op ever carries the `contract` fast-math flag. detectHost keeps the host CPU name and
// features, exactly as ExecutionEngine::create does when it builds the machine itself.
llvm::Expected<std::unique_ptr<llvm::TargetMachine>> createStrictFusionJitTargetMachine() {
    ensureLlvmTargetsRegistered();
    auto builder = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!builder) {
        return builder.takeError();
    }
    builder->getOptions().AllowFPOpFusion = llvm::FPOpFusion::Strict;
    builder->setCodeGenOptLevel(llvm::CodeGenOptLevel::Default);
    return builder->createTargetMachine();
}

}  // namespace

// ExecutionEngine::create over the lowered module, generating code with the strict-fusion target
// machine above. A failure is reported with its cause and yields null -- never an engine built on a
// default (non-strict) target machine. Exported (MLIREngine.h) rather than kept anonymous-namespace
// -private like createStrictFusionJitTargetMachine above: a lowering pipeline that produces its own
// already-LLVM-dialect module outside MLIREngine::compileModule's own CPU pipeline (the Triton CPU
// target's ttir->ttcir->tttcir->llir pipeline) needs this exact JIT-engine-plus-symbol-registration
// step without going through compileModule's dialect lowering. createStrictFusionJitTargetMachine
// stays reachable here unqualified: an anonymous namespace's members are ordinary members of the
// enclosing namespace for lookup purposes, in the same translation unit, regardless of which brace
// block encloses the call site.
std::string hostStrictFusionArchKey() {
    static const std::string cached = []() -> std::string {
        ensureLlvmTargetsRegistered();
        auto builder = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!builder) {
            llvm::consumeError(builder.takeError());
            return llvm::sys::getDefaultTargetTriple();
        }
        std::string key = builder->getTargetTriple().str();
        key.push_back(':');
        key.append(builder->getCPU());
        key.push_back(':');
        key.append(builder->getFeatures().getString());
        return key;
    }();
    return cached;
}

std::string strictFusionCompilerVersion() {
    return std::string("llvm-") + LLVM_VERSION_STRING + "-strictfp-v1";
}

bool emitStrictFusionObject(mlir::ModuleOp module, int optLevel, std::vector<char>& objBytesOut,
                            const std::string& packedWrapperEntryPoint) {
    objBytesOut.clear();
#if defined(SD_MLIR_HAS_LLVMIR_EXPORT) && defined(SD_MLIR_HAS_LEGACY_PM)
    registerLlvmIrTranslations(*module->getContext());
    llvm::LLVMContext llvmCtx;
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(module, llvmCtx);
    if (!llvmModule) {
        DSP_DIAG(COMPILE, "emitStrictFusionObject: translateModuleToLLVMIR failed");
        return false;
    }
    if (!packedWrapperEntryPoint.empty()) {
        llvm::Function* targetFn = llvmModule->getFunction(packedWrapperEntryPoint);
        if (targetFn == nullptr || targetFn->isDeclaration() || !targetFn->getReturnType()->isVoidTy()) {
            DSP_DIAG(COMPILE, "emitStrictFusionObject: cannot wrap non-void or missing entry '%s'",
                     packedWrapperEntryPoint.c_str());
            return false;
        }
        // Emit void _mlir_<entryPoint>(void**) matching mlir::ExecutionEngine::invokePacked
        // completely in memory (no ExecutionEngine::dumpToObjectFile / llvm::sys::RemoveFileOnSignal,
        // which would overwrite the JVM's SIGSEGV handler).
        llvm::Type* ptrTy = llvm::PointerType::getUnqual(llvmCtx);
        llvm::FunctionType* wrapTy = llvm::FunctionType::get(llvm::Type::getVoidTy(llvmCtx), {ptrTy}, false);
        llvm::Function* wrapFn = llvm::Function::Create(
            wrapTy, llvm::Function::ExternalLinkage, "_mlir_" + packedWrapperEntryPoint, llvmModule.get());
        llvm::BasicBlock* bb = llvm::BasicBlock::Create(llvmCtx, "entry", wrapFn);
        llvm::IRBuilder<> irb(bb);
        llvm::Value* argsArr = wrapFn->getArg(0);
        llvm::SmallVector<llvm::Value*, 16> callArgs;
        callArgs.reserve(targetFn->arg_size());
        unsigned idx = 0;
        for (llvm::Argument& arg : targetFn->args()) {
            llvm::Value* slotPtr = irb.CreateInBoundsGEP(ptrTy, argsArr, irb.getInt64(idx++));
            llvm::Value* valPtr = irb.CreateLoad(ptrTy, slotPtr);
            llvm::Value* val = irb.CreateLoad(arg.getType(), valPtr);
            callArgs.push_back(val);
        }
        irb.CreateCall(targetFn, callArgs);
        irb.CreateRetVoid();
    }
    auto targetMachine = createStrictFusionJitTargetMachine();
    if (!targetMachine) {
        DSP_DIAG(COMPILE, "emitStrictFusionObject: targetMachine failed: %s",
                 llvm::toString(targetMachine.takeError()).c_str());
        return false;
    }
    mlir::ExecutionEngine::setupTargetTripleAndDataLayout(llvmModule.get(), targetMachine->get());
    auto transformer =
        mlir::makeOptimizingTransformer(static_cast<unsigned>(optLevel), /*sizeLevel=*/0, targetMachine->get());
    if (llvm::Error err = transformer(llvmModule.get())) {
        DSP_DIAG(COMPILE, "emitStrictFusionObject: optimizer failed: %s", llvm::toString(std::move(err)).c_str());
        return false;
    }
    llvm::SmallVector<char, 0> buffer;
    llvm::raw_svector_ostream os(buffer);
    llvm::legacy::PassManager emitPM;
    if (targetMachine->get()->addPassesToEmitFile(emitPM, os, nullptr, llvm::CodeGenFileType::ObjectFile)) {
        DSP_DIAG(COMPILE, "emitStrictFusionObject: target machine cannot emit object file");
        return false;
    }
    emitPM.run(*llvmModule);
    if (buffer.empty()) return false;
    objBytesOut.assign(buffer.begin(), buffer.end());
    return true;
#else
    (void)module;
    (void)optLevel;
    (void)packedWrapperEntryPoint;
    return false;
#endif
}

namespace {
// Process-immortal shared LLJIT for loading cached CPU object files (TritonCpuTarget + MLIREngine).
// Sharing one LLJIT avoids constructing a brand-new TargetMachine, ExecutionSession, runtime symbol
// map, and DynamicLibrarySearchGenerator on every ~1 KB cached kernel load (400-900 us -> ~20-40 us).
// Intentionally leaked (matching MLIREngine::getInstance and TritonCpuTarget::kernelCachePtr) so
// __cxa_finalize never tears down LLJIT after libLLVM static registries have been destroyed.
struct SharedCpuObjectJit {
    std::mutex mtx;
    llvm::orc::LLJIT* jit = nullptr;
    uint64_t nextDylibId = 0;
    bool initFailed = false;
};

SharedCpuObjectJit& sharedCpuObjectJit() {
    static auto* instance = new SharedCpuObjectJit();
    return *instance;
}
}  // namespace

bool loadCpuObjectIntoJit(const std::vector<char>& objBytes, const std::string& symbolName,
                          std::shared_ptr<void>& ownerOut, void*& fnOut) {
    ownerOut.reset();
    fnOut = nullptr;
    if (objBytes.empty() || symbolName.empty()) return false;
    ensureLlvmTargetsRegistered();

    auto& shared = sharedCpuObjectJit();
    std::lock_guard<std::mutex> lock(shared.mtx);
    if (shared.jit == nullptr) {
        if (shared.initFailed) return false;
        auto jitOrErr = llvm::orc::LLJITBuilder().create();
        if (!jitOrErr) {
            shared.initFailed = true;
            DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: LLJIT creation failed: %s",
                     llvm::toString(jitOrErr.takeError()).c_str());
            return false;
        }
        auto jitOwner = std::move(*jitOrErr);
        auto& mainJD = jitOwner->getMainJITDylib();

        // Register shared host runtime symbols (sd_mlir_parallel_for et al.) identically to
        // createStrictFusionEngine so RTLD_LOCAL JNI deployments resolve every runtime call.
        llvm::orc::MangleAndInterner interner(jitOwner->getExecutionSession(), jitOwner->getDataLayout());
        llvm::orc::SymbolMap symbolMap;
        for (const auto& sym : mlirHostRuntimeSymbols()) {
            symbolMap[interner(sym.name)] = llvm::orc::ExecutorSymbolDef(
                llvm::orc::ExecutorAddr::fromPtr(sym.address),
                llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Callable);
        }
        if (auto err = mainJD.define(llvm::orc::absoluteSymbols(std::move(symbolMap)))) {
            shared.initFailed = true;
            DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: registerSymbols failed: %s",
                     llvm::toString(std::move(err)).c_str());
            return false;
        }
        auto procGen = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            jitOwner->getDataLayout().getGlobalPrefix());
        if (!procGen) {
            shared.initFailed = true;
            DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: process symbol generator failed: %s",
                     llvm::toString(procGen.takeError()).c_str());
            return false;
        }
        mainJD.addGenerator(std::move(*procGen));
        shared.jit = jitOwner.release();
    }

    const std::string jdName = "sd_cpu_obj_" + std::to_string(shared.nextDylibId++);
    auto jdOrErr = shared.jit->createJITDylib(jdName);
    if (!jdOrErr) {
        DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: createJITDylib '%s' failed: %s", jdName.c_str(),
                 llvm::toString(jdOrErr.takeError()).c_str());
        return false;
    }
    auto& jd = *jdOrErr;
    jd.addToLinkOrder(shared.jit->getMainJITDylib());

    auto memBuf = llvm::MemoryBuffer::getMemBufferCopy(
        llvm::StringRef(objBytes.data(), objBytes.size()), jdName + ".o");
    if (auto err = shared.jit->addObjectFile(jd, std::move(memBuf))) {
        DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: addObjectFile failed: %s",
                 llvm::toString(std::move(err)).c_str());
        return false;
    }
    auto symOrErr = shared.jit->lookup(jd, symbolName);
    if (!symOrErr) {
        DSP_DIAG(COMPILE, "loadCpuObjectIntoJit: lookup '%s' failed: %s", symbolName.c_str(),
                 llvm::toString(symOrErr.takeError()).c_str());
        return false;
    }
    fnOut = symOrErr->toPtr<void*>();
    if (fnOut == nullptr) return false;
    // Non-owning handle keeping non-null owner semantics for the process-immortal shared LLJIT.
    ownerOut = std::shared_ptr<void>(shared.jit, [](void*) {});
    return true;
}

std::unique_ptr<mlir::ExecutionEngine> createStrictFusionEngine(mlir::ModuleOp module, int optLevel) {
    // Per-stage JIT setup cost, shared by every MLIR-based lane (TIMING diagnostics).
    using Clock = std::chrono::steady_clock;
    const auto micros = [](Clock::time_point from, Clock::time_point to) {
        return static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(to - from).count());
    };
    const auto t0 = Clock::now();
    registerLlvmIrTranslations(*module->getContext());
    const auto tTranslations = Clock::now();
    auto targetMachine = createStrictFusionJitTargetMachine();
    const auto tTargetMachine = Clock::now();
    if (!targetMachine) {
        llvm::errs() << "MLIREngine: cannot create the strict FP-fusion JIT target machine: "
                     << llvm::toString(targetMachine.takeError()) << "\n";
        return nullptr;
    }

    mlir::ExecutionEngineOptions engineOptions;
    // Disable GDB/perf JIT notification listeners: GDBJITRegistrationListener
    // uses global unsynchronized state that deadlocks on JVM exit and adds
    // O(N^2) overhead across hundreds of JIT-compiled kernels.
    engineOptions.enableGDBNotificationListener = false;
    engineOptions.enablePerfNotificationListener = false;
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
    std::unique_ptr<mlir::ExecutionEngine> engine = std::move(*maybeEngine);
    const auto tEngine = Clock::now();

    // Explicit symbol registration (see MlirParallelRuntime.h's file comment):
    // mlir::ExecutionEngine's default lookup falls back to dlsym(RTLD_DEFAULT,
    // ...), which only sees the GLOBAL dlopen scope. JavaCPP loads this .so
    // RTLD_LOCAL via System.load, so every sd_mlir_* runtime entry point the
    // generated IR calls (sd_mlir_parallel_for et al.) would otherwise be
    // unresolvable inside the real JVM deployment. registerSymbols() installs
    // an explicit SymbolMap ahead of that fallback, so resolution no longer
    // depends on dlopen scope at all. Every createStrictFusionEngine caller
    // (CPU and ARM pipelines alike) goes through this one call site, and the
    // table itself lives in MlirParallelRuntime.cpp -- never hand-listed here.
    engine->registerSymbols([](llvm::orc::MangleAndInterner interner) {
        llvm::orc::SymbolMap symbolMap;
        for (const auto& sym : mlirHostRuntimeSymbols()) {
            symbolMap[interner(sym.name)] = llvm::orc::ExecutorSymbolDef(
                llvm::orc::ExecutorAddr::fromPtr(sym.address),
                llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Callable);
        }
        return symbolMap;
    });
    const auto tSymbols = Clock::now();
    DSP_DIAG(TIMING, "createStrictFusionEngine: translations=%lldus targetMachine=%lldus engineCreate=%lldus "
             "registerSymbols=%lldus total=%lldus",
             micros(t0, tTranslations), micros(tTranslations, tTargetMachine), micros(tTargetMachine, tEngine),
             micros(tEngine, tSymbols), micros(t0, tSymbols));

    return engine;
}

namespace {

// The JIT materializes code lazily, at the first lookup. Resolving the packed entry point here makes
// a kernel that cannot be materialized (an unresolved external symbol, a codegen failure) a compile
// failure -- cached as such, and declined by the platform CHECKs that precompile -- instead of an
// error at the first dispatch of an op the helper already accepted.
std::shared_ptr<CompiledKernel> createLinkedKernel(std::unique_ptr<mlir::ExecutionEngine> engine,
                                                   const std::string& entryPoint) {
    if (!engine) {
        return nullptr;
    }
    const auto lookupStart = std::chrono::steady_clock::now();
    auto packed = engine->lookupPacked(entryPoint);
    DSP_DIAG(TIMING, "MLIREngine: materialize '%s' (lookupPacked)=%lldus", entryPoint.c_str(),
             static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::steady_clock::now() - lookupStart).count()));
    if (!packed) {
        llvm::errs() << "MLIREngine: cannot materialize '" << entryPoint
                     << "': " << llvm::toString(packed.takeError()) << "\n";
        return nullptr;
    }
    return std::make_shared<CompiledKernel>(std::move(engine), entryPoint, *packed);
}

// Hosts without bf16 instructions (x86 before AVX512-BF16, AArch64 before FEAT_BF16) make LLVM
// legalize bf16 by promoting to f32 and rounding back through the __truncsfbf2 libcall, which only
// libgcc >= 13 / compiler-rt export. Expanding the arithmetic alone is not enough: a bf16 value that
// only moves (a load feeding the integer expansion) is still promoted, and its bitcast to i16 becomes
// that libcall. The shared lowering (mlir/passes/BFloat16Storage.h, also run by Vulkan) promotes bf16
// math/arith to f32 between explicit roundings, stores every bf16 value as i16, and expands the
// roundings into the integer round-to-nearest-even sequence with NaN -> 0x7FC0, the same algorithm
// as bfloat16::operator=(float). f16 keeps its existing lowering. The CPU kernels address memory
// with llvm.load/llvm.store (CpuIRBuilder, CpuKernelExprLane), which move bits only.
bool cpuBFloat16BitMover(mlir::Operation* op) {
    return llvm::isa<mlir::LLVM::LoadOp, mlir::LLVM::StoreOp>(op);
}

void addBFloat16SoftwareLowering(mlir::PassManager& pm) {
    sd::mlirpasses::addBFloat16SoftwareLowering(pm, "MLIR CPU", &cpuBFloat16BitMover);
}

#ifdef SD_MLIR_HAS_LLVMIR_EXPORT
// Whether `inst` computes on bfloat values rather than only moving them. On a host without bf16
// instructions the code generator legalizes each such instruction through f32 and rounds back with
// the __truncsfbf2 libcall -- what addBFloat16SoftwareLowering keeps out of every kernel.
bool computesOnBFloat16(const llvm::Instruction& inst) {
    switch (inst.getOpcode()) {
        case llvm::Instruction::Load:
        case llvm::Instruction::Store:
        case llvm::Instruction::BitCast:
        case llvm::Instruction::PHI:
        case llvm::Instruction::Select:
        case llvm::Instruction::ExtractElement:
        case llvm::Instruction::InsertElement:
        case llvm::Instruction::ShuffleVector:
        case llvm::Instruction::ExtractValue:
        case llvm::Instruction::InsertValue:
        case llvm::Instruction::Freeze:
        case llvm::Instruction::Ret:
            return false;
        default:
            break;
    }
    auto isBFloat16 = [](const llvm::Type* type) { return type->getScalarType()->isBFloatTy(); };
    if (isBFloat16(inst.getType())) return true;
    for (const llvm::Use& operand : inst.operands()) {
        if (isBFloat16(operand->getType())) return true;
    }
    return false;
}

// DSP_DIAG(JIT) report of `module`'s bf16-computing instructions at one pipeline `stage`: the first
// kMaxReported, each with its function, then the total.
void reportBFloat16Computation(llvm::Module& module, const char* stage, const std::string& entryPoint) {
    constexpr int kMaxReported = 32;
    int total = 0;
    for (llvm::Function& function : module) {
        for (llvm::Instruction& inst : llvm::instructions(function)) {
            if (!computesOnBFloat16(inst)) continue;
            ++total;
            if (total > kMaxReported) continue;
            std::string text;
            llvm::raw_string_ostream os(text);
            inst.print(os);
            os.flush();
            DSP_DIAG(JIT, "MLIREngine '%s' %s module: bf16 computation in @%s:%s", entryPoint.c_str(), stage,
                     function.getName().str().c_str(), text.c_str());
        }
    }
    DSP_DIAG(JIT, "MLIREngine '%s' %s module: %d bf16-computing instruction(s)", entryPoint.c_str(), stage,
             total);
}
#endif

// A lowered module whose kernel could not be built or materialized: names, under DSP_DIAG(JIT),
// every instruction that still computes on bf16 -- as translated, and after the JIT's own optimizer
// -- so a bf16 operation that escaped addBFloat16SoftwareLowering (an unresolved __truncsfbf2) is
// identified, along with whether the optimizer formed it. Failure path only, JIT category only.
void diagnoseUnmaterializedKernel(mlir::ModuleOp module, int optLevel, const std::string& entryPoint) {
#ifdef SD_MLIR_HAS_LLVMIR_EXPORT
    if (!DSP_DIAG_ENABLED(JIT)) return;
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(module, context);
    if (!llvmModule) {
        DSP_DIAG(JIT, "MLIREngine '%s': the lowered module does not translate to LLVM IR", entryPoint.c_str());
        return;
    }
    reportBFloat16Computation(*llvmModule, "translated", entryPoint);
    auto targetMachine = createStrictFusionJitTargetMachine();
    if (!targetMachine) {
        DSP_DIAG(JIT, "MLIREngine '%s': no JIT target machine to replay the optimizer: %s", entryPoint.c_str(),
                 llvm::toString(targetMachine.takeError()).c_str());
        return;
    }
    // ExecutionEngine::create's order: target triple and data layout, then the transformer.
    mlir::ExecutionEngine::setupTargetTripleAndDataLayout(llvmModule.get(), targetMachine->get());
    auto transformer =
        mlir::makeOptimizingTransformer(static_cast<unsigned>(optLevel), /*sizeLevel=*/0, targetMachine->get());
    if (llvm::Error error = transformer(llvmModule.get())) {
        DSP_DIAG(JIT, "MLIREngine '%s': optimizer replay failed: %s", entryPoint.c_str(),
                 llvm::toString(std::move(error)).c_str());
        return;
    }
    reportBFloat16Computation(*llvmModule, "optimized", entryPoint);
#else
    (void)module;
    (void)optLevel;
    (void)entryPoint;
#endif
}

}  // namespace

// On-demand textual evidence for an FP-contraction investigation (never a one-off printf):
// every successfully lowered module, when DSP_DIAG(JIT) is enabled at DSP_LEVEL_FULL, is dumped
// in its three realizations -- the post-lowering LLVM-dialect MLIR, the real LLVM IR after the
// SAME optimizer replay createLinkedKernel's engine runs (makeOptimizingTransformer), and the
// Strict-target-machine assembly -- so a `contract`/`fast` flag, an llvm.fmuladd/llvm.fma call,
// or a `vfmadd*` instruction is something to grep for, not infer. Entirely self-gated behind
// DSP_DIAG_ENABLED(JIT) + DSP_LEVEL_FULL (one atomic load + branch when disabled, the same cost
// model as the DSP_DIAG macro family) and works from an independent LLVMContext/module via
// translateModuleToLLVMIR -- it never mutates `module`, never touches the engine
// createStrictFusionEngine builds for real execution, and never affects the compiled kernel.
void dumpCpuMlirArtifacts(mlir::ModuleOp module, int optLevel, const std::string& entryPoint) {
#if defined(SD_MLIR_HAS_LLVMIR_EXPORT) && defined(SD_MLIR_HAS_TARGET_MACHINE) && \
    defined(SD_MLIR_HAS_TARGET_REGISTRY) && defined(SD_MLIR_HAS_LEGACY_PM)
    if (!DSP_DIAG_ENABLED(JIT)) return;
    if (sd::graph::DspDiagnostics::getInstance().getLevel() != sd::graph::DSP_LEVEL_FULL) return;

    // Directory: alongside the configured DSP diagnostics file (-Dnd4j.dsp.diagnostics.file),
    // else the process temp dir. Reads the existing Environment accessor only -- no new setting.
    std::string dir;
    const std::string& diagFile = sd::Environment::getInstance().dsp().diagnosticsFile();
    if (!diagFile.empty()) {
        const size_t slash = diagFile.find_last_of("/\\");
        dir = (slash == std::string::npos) ? std::string(".") : diagFile.substr(0, slash);
    } else {
        dir = "/tmp";
    }
    llvm::sys::fs::create_directories(dir);

    static std::atomic<uint64_t> dumpCounter{0};
    const uint64_t salted = (std::hash<std::string>{}(entryPoint)) ^
                            ((dumpCounter.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9E3779B97F4A7C15ull);
    char hashBuf[9];
    std::snprintf(hashBuf, sizeof(hashBuf), "%08llx", static_cast<unsigned long long>(salted & 0xFFFFFFFFull));
    const std::string base = dir + "/" + entryPoint + "-" + hashBuf;

    // (1) Post-lowering LLVM-dialect MLIR, exactly what options.debugDumps prints to stderr.
    {
        std::error_code ec;
        llvm::raw_fd_ostream os(base + ".llvm.mlir", ec, llvm::sys::fs::OF_Text);
        if (!ec) {
            module.print(os);
            os.flush();
        }
    }

    // (2) Real LLVM IR after the same optimizer replay the JIT's own engine runs. Independent
    // LLVMContext/module: diagnoseUnmaterializedKernel's existing pattern, reused verbatim.
    llvm::LLVMContext diagCtx;
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(module, diagCtx);
    if (!llvmModule) {
        DSP_DIAG(JIT, "MLIREngine '%s': dump requested but the module does not translate to LLVM IR",
                 entryPoint.c_str());
        return;
    }
    auto targetMachine = createStrictFusionJitTargetMachine();
    if (!targetMachine) {
        DSP_DIAG(JIT, "MLIREngine '%s': dump requested but no strict-fusion target machine: %s",
                 entryPoint.c_str(), llvm::toString(targetMachine.takeError()).c_str());
        return;
    }
    mlir::ExecutionEngine::setupTargetTripleAndDataLayout(llvmModule.get(), targetMachine->get());
    auto transformer =
        mlir::makeOptimizingTransformer(static_cast<unsigned>(optLevel), /*sizeLevel=*/0, targetMachine->get());
    if (llvm::Error error = transformer(llvmModule.get())) {
        DSP_DIAG(JIT, "MLIREngine '%s': dump requested but optimizer replay failed: %s", entryPoint.c_str(),
                 llvm::toString(std::move(error)).c_str());
        return;
    }
    {
        std::error_code ec;
        llvm::raw_fd_ostream os(base + ".ll", ec, llvm::sys::fs::OF_Text);
        if (!ec) {
            llvmModule->print(os, nullptr);
            os.flush();
        }
    }

    // (3) Assembly from the SAME Strict target machine -- ground truth for vfmadd vs
    // separate vmulsd+vaddsd, reusing the AOT path's addPassesToEmitFile pattern verbatim.
    {
        std::error_code ec;
        llvm::raw_fd_ostream os(base + ".s", ec, llvm::sys::fs::OF_Text);
        if (!ec) {
            llvm::legacy::PassManager emitPM;
            if (!targetMachine->get()->addPassesToEmitFile(emitPM, os, nullptr,
                                                           llvm::CodeGenFileType::AssemblyFile)) {
                emitPM.run(*llvmModule);
                os.flush();
            } else {
                DSP_DIAG(JIT, "MLIREngine '%s': dump requested but the target machine can't emit assembly",
                         entryPoint.c_str());
            }
        }
    }

    DSP_DIAG(JIT, "MLIREngine '%s': dumped CPU-MLIR diagnostic artifacts to %s{.llvm.mlir,.ll,.s}",
             entryPoint.c_str(), base.c_str());
#else
    (void)module;
    (void)optLevel;
    (void)entryPoint;
#endif
}

namespace {

// Every dialect the CPU/ARM/Vulkan lowering pipelines load, over the ONE shared libnd4j
// dialect-extension set (graph/MlirContextSetup.h: inliner, ConvertToLLVM and the
// bufferization/subset/value-bounds/allocation models those dialects promise), plus the
// AMX conversion interface only this engine's pipeline lowers.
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

    sd::graph::registerSharedMlirExtensions(registry);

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
                               const std::string& entryPoint,
                               PackedFnPtr packedFn)
    : _engine(std::move(engine)), _packedFn(packedFn), _entryPoint(entryPoint) {}

CompiledKernel::CompiledKernel(std::shared_ptr<void> cachedOwner,
                               PackedFnPtr packedFn,
                               const std::string& entryPoint)
    : _cachedOwner(std::move(cachedOwner)), _packedFn(packedFn), _entryPoint(entryPoint) {}

CompiledKernel::~CompiledKernel() = default;

CompiledKernel::CompiledKernel(CompiledKernel&& other) noexcept
    : _engine(std::move(other._engine)),
      _cachedOwner(std::move(other._cachedOwner)),
      _packedFn(other._packedFn),
      _entryPoint(std::move(other._entryPoint)) {
    other._packedFn = nullptr;
}

CompiledKernel& CompiledKernel::operator=(CompiledKernel&& other) noexcept {
    if (this != &other) {
        _engine = std::move(other._engine);
        _cachedOwner = std::move(other._cachedOwner);
        _packedFn = other._packedFn;
        _entryPoint = std::move(other._entryPoint);
        other._packedFn = nullptr;
    }
    return *this;
}

bool CompiledKernel::execute(const std::vector<NDArray*>& inputs,
                             const std::vector<NDArray*>& outputs,
                             const std::vector<NDArray*>& scratch,
                             NDArray* randomState) {
    if (!isValid()) {
        return false;
    }

    // The fused_kernel ABI (graph/FusedKernelAbi.h), the same one every engine running the module binds.
    sd::graph::FusedKernelArguments arguments;
    if (!arguments.pack(inputs, outputs, scratch, randomState)) return false;

    if (_packedFn != nullptr) {
        _packedFn(arguments.entries().data());
        return true;
    }

    // Invoke the JIT-compiled function
    // An llvm::Error must be consumed: streaming it does not mark it checked, and an unchecked
    // Error aborts the process when destroyed (a failed BFLOAT16 dispatch killed the JVM this way).
    auto error = _engine->invokePacked(_entryPoint, arguments.entries());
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
    ensureLlvmTargetsRegistered();
}

MLIREngine::~MLIREngine() = default;

bool MLIREngine::initialize() {
    // Eager helpers and DSP plans can arrive on different threads at startup.
    // Publish the fully registered context once, never replace a live context.
    static std::mutex initializeMutex;
    std::lock_guard<std::mutex> lock(initializeMutex);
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

    registerLlvmIrTranslations(*_context);

    _initialized = true;
    return true;
}

namespace {

// INC-8937 option B: a DSP_DIAG(COMPILE) trace of the lowering pipeline, one line after every pass: the pass, the op
// count and printed size of the module it left, a hash of that printed IR (so an identical module repeating across
// passes is told apart from a module that keeps growing), and the wall time since the previous pass. Diagnostics only:
// it prints the IR to a private string, never mutates it, and is attached only under COMPILE at DSP_LEVEL_FULL.
class CompileIrTrace : public mlir::PassInstrumentation {
 public:
  explicit CompileIrTrace(std::string entryPoint)
      : _entryPoint(std::move(entryPoint)), _previous(std::chrono::steady_clock::now()) {}

  void runAfterPass(mlir::Pass* pass, mlir::Operation* op) override {
    long long ops = 0;
    op->walk([&](mlir::Operation*) { ++ops; });
    std::string text;
    llvm::raw_string_ostream os(text);
    // Nested passes (e.g. FuncOp ConvertLinalgToLoopsPass) run concurrently across sibling functions
    // under MLIRContext's thread pool. Without useLocalScope(), op->print() walks up to the parent
    // ModuleOp and races with sibling threads mutating other functions (SIGABRT in dyn_cast<OpResult>).
    op->print(os, mlir::OpPrintingFlags().useLocalScope());
    os.flush();
    std::lock_guard<std::mutex> lock(_mu);
    const auto now = std::chrono::steady_clock::now();
    const long long sinceUs = std::chrono::duration_cast<std::chrono::microseconds>(now - _previous).count();
    DSP_DIAG(COMPILE, "MLIREngine '%s' pass #%d '%s': ops=%lld irBytes=%zu irHash=%016llx sincePrevUs=%lld",
             _entryPoint.c_str(), _index, pass->getName().str().c_str(), ops, text.size(),
             static_cast<unsigned long long>(std::hash<std::string>{}(text)), sinceUs);
    ++_index;
    _previous = std::chrono::steady_clock::now();
  }

 private:
  std::string _entryPoint;
  std::mutex _mu;
  std::chrono::steady_clock::time_point _previous;
  int _index = 0;
};

}  // namespace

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

    // Persistent ELF object cache via centralized JitArtifactDiskCache (KernelArtifactStore, ADR-0191).
    // Checked BEFORE running buildHostCPUPipeline so warm runs skip all MLIR lowering passes and LLVM codegen.
    const bool bypassDiskCache =
        options.debugDumps ||
        (DSP_DIAG_ENABLED(JIT) &&
         sd::graph::DspDiagnostics::getInstance().getLevel() == sd::graph::DSP_LEVEL_FULL) ||
        (DSP_DIAG_ENABLED(COMPILE) &&
         sd::graph::DspDiagnostics::getInstance().getLevel() == sd::graph::DSP_LEVEL_FULL);
    const bool armTarget =
        isArmHost() || options.aotTarget == AOTTarget::AARCH64_LINUX ||
        options.aotTarget == AOTTarget::AARCH64_ANDROID;
    std::string sourceIr;
    sd::graph::JitArtifactRequest cacheReq;
    bool diskCacheEligible = !bypassDiskCache && !entryPoint.empty();
    if (diskCacheEligible) {
        llvm::raw_string_ostream irOs(sourceIr);
        module->print(irOs);
        irOs.flush();
        cacheReq.engine = "mlir-cpu";
        cacheReq.compilerVersion = strictFusionCompilerVersion();
        cacheReq.targetArch = hostStrictFusionArchKey();
        cacheReq.options = {
            "entry=" + entryPoint,
            "opt=" + std::to_string(options.optLevel),
            "arm=" + std::string(armTarget ? "1" : "0"),
            "enOpt=" + std::string(options.enableOptimizations ? "1" : "0"),
            "enVec=" + std::string(options.enableVectorization ? "1" : "0"),
            "enAff=" + std::string(options.enableAffineOptimizations ? "1" : "0"),
            "x86v=" + std::string(options.enableX86Vector ? "1" : "0"),
            "amx=" + std::string(options.enableAMX ? "1" : "0"),
            "neon=" + std::string(options.enableArmNeon ? "1" : "0"),
            "sve=" + std::string(options.enableArmSVE ? "1" : "0"),
            "sme=" + std::string(options.enableArmSME ? "1" : "0"),
            "tile=" + std::to_string(options.tileSize),
        };
        cacheReq.source = &sourceIr;

        std::vector<char> cachedObj;
        const auto loadStart = std::chrono::steady_clock::now();
        if (sd::graph::JitArtifactDiskCache::load(cacheReq, cachedObj)) {
            std::shared_ptr<void> owner;
            void* fn = nullptr;
            if (loadCpuObjectIntoJit(cachedObj, "_mlir_" + entryPoint, owner, fn)) {
                DSP_DIAG(TIMING, "MLIREngine: disk cache HIT '%s' (load=%lldus, bytes=%zu)",
                         entryPoint.c_str(),
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - loadStart).count()),
                         cachedObj.size());
                return std::make_shared<CompiledKernel>(
                    std::move(owner), reinterpret_cast<CompiledKernel::PackedFnPtr>(fn), entryPoint);
            }
            sd::graph::JitArtifactDiskCache::evict(cacheReq);
        }
    }

    // The host-CPU lowering pipeline, for an ARM target on an ARM host or an AArch64 AOT target.
    mlir::PassManager pm(_context.get());
    buildHostCPUPipeline(pm, options, armTarget);

    if (DSP_DIAG_ENABLED(COMPILE) &&
        sd::graph::DspDiagnostics::getInstance().getLevel() == sd::graph::DSP_LEVEL_FULL) {
        pm.addInstrumentation(std::make_unique<CompileIrTrace>(entryPoint));
    }

    // Run the lowering pipeline
    if (mlir::failed(pm.run(*module))) {
        return nullptr;
    }

    if (options.debugDumps) {
        module->dump();
    }

    // DSP_DIAG(JIT)-gated artifact dump (see dumpCpuMlirArtifacts): zero-cost unless the JIT
    // category is enabled at DSP_LEVEL_FULL. Runs for every lowering pipeline that reaches this
    // shared compileModule (CPU and ARM, and any other MLIR-based lane routed through this
    // same engine), independent of whether the real JIT engine below succeeds.
    dumpCpuMlirArtifacts(*module, options.optLevel, entryPoint);

    // Execution engine on the strict FP-fusion JIT target machine.
    // On a disk-cache-eligible miss, emit the ELF (with _mlir_<entryPoint> wrapper) entirely
    // in memory, store into centralized JitArtifactDiskCache, and load via LLJIT so both miss
    // and hit paths execute the exact same ELF bytes with zero temp files or signal-handler touches.
    if (diskCacheEligible) {
        const auto emitStart = std::chrono::steady_clock::now();
        std::vector<char> objBytes;
        if (emitStrictFusionObject(*module, options.optLevel, objBytes, entryPoint) && !objBytes.empty()) {
            sd::graph::JitArtifactDiskCache::store(cacheReq, objBytes);
            std::shared_ptr<void> owner;
            void* fn = nullptr;
            if (loadCpuObjectIntoJit(objBytes, "_mlir_" + entryPoint, owner, fn)) {
                DSP_DIAG(TIMING, "MLIREngine: materialize '%s' (emit+store+load)=%lldus bytes=%zu",
                         entryPoint.c_str(),
                         static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - emitStart).count()),
                         objBytes.size());
                return std::make_shared<CompiledKernel>(
                    std::move(owner), reinterpret_cast<CompiledKernel::PackedFnPtr>(fn), entryPoint);
            }
        }
    }

    std::shared_ptr<CompiledKernel> kernel =
        createLinkedKernel(createStrictFusionEngine(*module, options.optLevel), entryPoint);
    if (!kernel) diagnoseUnmaterializedKernel(*module, options.optLevel, entryPoint);
    return kernel;
}

// The one host-CPU pipeline: x86 and ARM ran two copies of this pass list that differed only in the
// NEON/SME and vector->LLVM guards. `armTarget` is the compilation target. An ARM target always takes
// the NEON/SME lowerings and the generic vector->LLVM conversion; another target takes NEON/SME only
// on an ARM host, and vector->LLVM only with enableX86Vector.
void MLIREngine::buildHostCPUPipeline(mlir::PassManager& pm,
                                      const MLIRCompileOptions& options,
                                      bool armTarget) {
    const bool wasmTarget = (options.aotTarget == AOTTarget::WASM32 ||
                             options.aotTarget == AOTTarget::WASM64);
    const bool wasm32Target = (options.aotTarget == AOTTarget::WASM32);
    const bool armLowerings = !wasmTarget && (armTarget || isArmHostCompilationTarget());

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
    if (options.enableVectorization && options.enableArmNeon && armLowerings) {
        pm.addPass(mlir::createConvertArmNeon2dToIntrPass());
    }
#endif
#if defined(SD_MLIR_HAS_VECTOR_TO_ARMSME_PASS) && defined(SD_MLIR_HAS_ARMSME_TO_LLVM_PASS)
    if (options.enableVectorization && options.enableArmSME && armLowerings) {
        pm.addPass(mlir::createConvertVectorToArmSMEPass());
        // ConvertArmSMEToLLVM is an InterfacePass<FunctionOpInterface>, not a ModuleOp pass.
        pm.addNestedPass<mlir::func::FuncOp>(
            mlir::createConvertArmSMEToLLVMPass(/*dumpTileLiveRanges=*/false));
    }
#endif
#ifdef SD_MLIR_HAS_VECTOR_TO_LLVM_PASS
    if (options.enableVectorization && (armTarget || wasmTarget || options.enableX86Vector)) {
        pm.addPass(mlir::createConvertVectorToLLVMPass());
    }
#endif
    // Vector lowering seeds insert chains (vector.extract_strided_slice,
    // shape_cast, from_elements) with ub.poison; it has no LLVM IR translation
    // of its own and must become llvm.mlir.poison before export.
    pm.addPass(mlir::createUBToLLVMConversionPass());
    if (wasm32Target) {
        mlir::ConvertFuncToLLVMPassOptions funcOpts;
        funcOpts.indexBitwidth = 32;
        pm.addPass(mlir::createConvertFuncToLLVMPass(funcOpts));

        mlir::FinalizeMemRefToLLVMConversionPassOptions memrefOpts;
        memrefOpts.indexBitwidth = 32;
        pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memrefOpts));

        mlir::ConvertControlFlowToLLVMPassOptions cfOpts;
        cfOpts.indexBitwidth = 32;
        pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOpts));

        mlir::ArithToLLVMConversionPassOptions arithOpts;
        arithOpts.indexBitwidth = 32;
        pm.addPass(mlir::createArithToLLVMConversionPass(arithOpts));
    } else {
        pm.addPass(mlir::createConvertFuncToLLVMPass());
        pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
        pm.addPass(mlir::createConvertControlFlowToLLVMPass());
        pm.addPass(mlir::createArithToLLVMConversionPass());
    }
#ifdef SD_MLIR_HAS_MATH_TO_LLVM_PASS
    pm.addPass(mlir::createConvertMathToLLVMPass());
#endif

    // Final cleanup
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

    buildHostCPUPipeline(pm, options, isArmTarget);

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
    const bool isWasmTarget = (options.aotTarget == AOTTarget::WASM32 ||
                               options.aotTarget == AOTTarget::WASM64);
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
    } else if (isWasmTarget) {
        cpu = "generic";
        features = "+simd128,+bulk-memory,+nontrapping-fptoint";
    }

    // Create target machine. FP-op fusion pinned to Strict, as for the JIT (createStrictFusionEngine):
    // only explicit fma ops fuse.
    llvm::TargetOptions targetOpts;
    targetOpts.AllowFPOpFusion = llvm::FPOpFusion::Strict;
    const llvm::Reloc::Model relocModel = isWasmTarget ? llvm::Reloc::Static : llvm::Reloc::PIC_;
#if LLVM_VERSION_MAJOR >= 22
    auto targetMachine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(llvm::Triple(triple), cpu, features,
                                    targetOpts, relocModel));
#else
    auto targetMachine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(triple, cpu, features,
                                    targetOpts, relocModel));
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

} // namespace mlir_runtime
} // namespace sd

#endif // HAVE_MLIR
