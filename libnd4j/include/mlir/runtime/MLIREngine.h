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

#ifndef SD_MLIR_RUNTIME_MLIRENGINE_H
#define SD_MLIR_RUNTIME_MLIRENGINE_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <mutex>

// Forward declarations for MLIR types
namespace mlir {
class MLIRContext;
class ModuleOp;
class PassManager;
class ExecutionEngine;
template <typename T> class OwningOpRef;
}  // namespace mlir

namespace sd {

// Forward declaration
class NDArray;

namespace mlir_runtime {

/// Represents a compiled kernel that can be executed
class CompiledKernel {
public:
    using PackedFnPtr = void (*)(void**);

    CompiledKernel() = default;
    CompiledKernel(std::unique_ptr<mlir::ExecutionEngine> engine,
                   const std::string& entryPoint,
                   PackedFnPtr packedFn = nullptr);
    CompiledKernel(std::shared_ptr<void> cachedOwner,
                   PackedFnPtr packedFn,
                   const std::string& entryPoint);
    ~CompiledKernel();

    CompiledKernel(CompiledKernel&& other) noexcept;
    CompiledKernel& operator=(CompiledKernel&& other) noexcept;

    // Non-copyable
    CompiledKernel(const CompiledKernel&) = delete;
    CompiledKernel& operator=(const CompiledKernel&) = delete;

    /// Execute the compiled kernel with given inputs and outputs
    /// @param inputs Vector of input NDArray pointers
    /// @param outputs Vector of output NDArray pointers
    /// @param scratch ADR-0144/G1: a data-dependent-extent (compaction) dispatch's own
    ///        KernelStages scratch, as the caller's own per-invocation host-backed NDArray
    ///        views (see MlirCpuGraphBackend::executeCompiledSegment). Empty for every other
    ///        kernel, which CpuIRBuilder.cpp's buildModule compiled with no such extra memref
    ///        arguments.
    /// @param randomState Optional trailing RNG-state argument (4x UINT32 Philox words), for a
    ///        module CpuIRBuilder.cpp compiled with one extra memref argument for a
    ///        CONSTANT_GENERATION row (see graph/FusedKernelAbi.h's FusedKernelArguments::pack
    ///        and graph/cpu/CpuRandomProgram.cpp). Null for every ordinary (non-RNG) kernel.
    /// @return true if execution succeeded
    bool execute(const std::vector<NDArray*>& inputs,
                 const std::vector<NDArray*>& outputs,
                 const std::vector<NDArray*>& scratch = {},
                 NDArray* randomState = nullptr);

    /// Check if kernel is valid and ready for execution
    bool isValid() const { return _packedFn != nullptr || _engine != nullptr; }

    /// Get the entry point function name
    const std::string& getEntryPoint() const { return _entryPoint; }

private:
    std::unique_ptr<mlir::ExecutionEngine> _engine;
    std::shared_ptr<void> _cachedOwner;
    PackedFnPtr _packedFn = nullptr;
    std::string _entryPoint;
};

/// Target architecture for AOT compilation
enum class AOTTarget {
    HOST,               // Compile for the host machine (default JIT)
    AARCH64_LINUX,      // ARM64 Linux (generic)
    AARCH64_ANDROID,    // ARM64 Android (NDK target)
    X86_64_LINUX,       // x86_64 Linux
    WASM32,             // WebAssembly 32-bit (wasm32-unknown-unknown +simd128)
    WASM64,             // WebAssembly 64-bit (wasm64-unknown-unknown +simd128)
};

/// Configuration for MLIR compilation
struct MLIRCompileOptions {
    bool enableOptimizations = true;
    bool enableVectorization = true;
    bool enableAffineOptimizations = true;
    bool enableX86Vector = true;
    bool enableAMX = true;
    bool enableArmNeon = true;
    bool enableArmSVE = true;
    bool enableArmSME = true;
    bool enableParallelization = false;
    int optLevel = 2;  // 0-3
    int tileSize = 32;
    bool debugDumps = false;

    // AOT compilation settings
    AOTTarget aotTarget = AOTTarget::HOST;
    bool aotMode = false;  // true = AOT (emit object file), false = JIT

    // ARM-specific tuning
    int armTileSize = 16;       // Smaller tiles for ARM L1 cache (typically 32-64KB)
    int armVectorWidth = 128;   // NEON is 128-bit; SVE is scalable
    bool armDotProduct = false;  // ARMv8.2+ dot product instructions
};

/// Main MLIR JIT compilation engine
/// Singleton pattern for global access
class MLIREngine {
public:
    /// Get the singleton instance
    static MLIREngine& getInstance();

    // Delete copy/move constructors
    MLIREngine(const MLIREngine&) = delete;
    MLIREngine& operator=(const MLIREngine&) = delete;
    MLIREngine(MLIREngine&&) = delete;
    MLIREngine& operator=(MLIREngine&&) = delete;

    /// Initialize the MLIR engine
    /// Must be called before any compilation
    bool initialize();

    /// Check if engine is initialized
    bool isInitialized() const { return _initialized; }

    /// Get the MLIR context (for building modules externally)
    mlir::MLIRContext* getContext() { return _context.get(); }

    /// Compile a pre-built MLIR module through the CPU lowering pipeline.
    /// The caller builds the module using the shared KernelSpec lane.
    /// @param module Pre-built MLIR module (takes ownership)
    /// @param entryPoint Name of the entry function in the module
    /// @param options Compilation options
    /// @return Compiled kernel or nullptr on failure
    std::shared_ptr<CompiledKernel> compileModule(
        mlir::OwningOpRef<mlir::ModuleOp> module,
        const std::string& entryPoint,
        const MLIRCompileOptions& options = MLIRCompileOptions());

    /// AOT compile a pre-built MLIR module to an object file for cross-compilation.
    /// @param module Pre-built MLIR module (takes ownership)
    /// @param entryPoint Name of the entry function in the module
    /// @param outputPath Path to write the .o object file
    /// @param options Compilation options (must have aotMode=true, aotTarget set)
    /// @return true if compilation succeeded
    bool compileToObjectFile(
        mlir::OwningOpRef<mlir::ModuleOp> module,
        const std::string& entryPoint,
        const std::string& outputPath,
        const MLIRCompileOptions& options);

    /// Get the LLVM target triple string for a given AOT target.
    static std::string getTargetTriple(AOTTarget target);

    /// Check if the current host is an ARM target.
    static bool isArmHost();

    /// Get recommended compile options for an ARM Android target.
    static MLIRCompileOptions getArmAndroidDefaults();

    /// Get recommended compile options for a WebAssembly AOT target (SIMD128 + bulk-memory).
    static MLIRCompileOptions getWebAssemblyDefaults(bool wasm64 = false);

private:
    MLIREngine();
    ~MLIREngine();

    /// The one host-CPU lowering pipeline (x86 and ARM, JIT and AOT). `armTarget`
    /// names the compilation target: an ARM target always takes the NEON/SME
    /// lowerings and the generic vector->LLVM conversion.
    void buildHostCPUPipeline(mlir::PassManager& pm, const MLIRCompileOptions& options, bool armTarget);

private:
    std::unique_ptr<mlir::MLIRContext> _context;
    std::atomic<bool> _initialized{false};
};

/// Build a JIT execution engine for an already-lowered LLVM-dialect module,
/// pinned to Strict FP-op fusion and registered against the shared host
/// runtime symbol table (MlirParallelRuntime.h), exactly as
/// MLIREngine::compileModule's own CPU/ARM pipeline does internally. Exposed
/// as a free function (not a compileModule call) for a lowering pipeline
/// that produces its own LLVM-dialect module without going through
/// MLIREngine's CPU pipeline's own dialect lowering (affine/scf/vector ->
/// llvm) -- e.g. the Triton CPU target's own
/// ttir -> ttcir -> tttcir -> llir pipeline, which arrives at the `llvm`
/// MLIR dialect through triton-cpu's own passes instead of
/// MLIREngine::buildHostCPUPipeline. Returns null on failure (logged via
/// llvm::errs()), exactly like every other createStrictFusionEngine caller.
std::unique_ptr<mlir::ExecutionEngine> createStrictFusionEngine(mlir::ModuleOp module, int optLevel);

/// Host target triple + CPU name + feature string for strict-fusion CPU JIT artifacts.
std::string hostStrictFusionArchKey();

/// Compiler/ABI version string for strict-fusion CPU JIT ELF artifacts.
std::string strictFusionCompilerVersion();

/// Emit an already-lowered LLVM-dialect MLIR module to an in-memory ELF object file
/// using the same Strict FP-fusion target machine and optimizer as createStrictFusionEngine.
/// If `packedWrapperEntryPoint` is non-empty, also emits `void _mlir_<entryPoint>(void**)`
/// matching mlir::ExecutionEngine::invokePacked's scalar-pointer-array ABI (in memory,
/// never calling ExecutionEngine::dumpToObjectFile / RemoveFileOnSignal).
bool emitStrictFusionObject(mlir::ModuleOp module, int optLevel, std::vector<char>& objBytesOut,
                            const std::string& packedWrapperEntryPoint = std::string());

/// Load a cached native ELF object into an Orc LLJIT registered against mlirHostRuntimeSymbols()
/// and the process's dynamic libraries, resolving `symbolName`.
bool loadCpuObjectIntoJit(const std::vector<char>& objBytes, const std::string& symbolName,
                          std::shared_ptr<void>& ownerOut, void*& fnOut);

/// DSP_DIAG(JIT)-gated (DSP_LEVEL_FULL only) dump of an already-lowered
/// LLVM-dialect module as <entryPoint>-<hash>{.llvm.mlir,.ll,.s} beside the
/// configured DSP diagnostics file: the MLIR, the LLVM IR after the same
/// optimizer replay createStrictFusionEngine runs, and the Strict target
/// machine's assembly. Never mutates `module`; a no-op when diagnostics are off.
/// Shared by MLIREngine::compileModule and every createStrictFusionEngine caller
/// (e.g. the Triton CPU target) so their kernels are inspectable the same way.
void dumpCpuMlirArtifacts(mlir::ModuleOp module, int optLevel, const std::string& entryPoint);

} // namespace mlir_runtime
} // namespace sd

#endif // SD_MLIR_RUNTIME_MLIRENGINE_H
