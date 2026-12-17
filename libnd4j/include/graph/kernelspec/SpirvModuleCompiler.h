/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_SPIRVMODULECOMPILER_H
#define LIBND4J_KERNELSPEC_SPIRVMODULECOMPILER_H

#include <config.h>

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/SpirvTargetProfile.h>

#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Pass/PassManager.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

/**
 * Shared MLIR/SPIR-V compilation state for SHADER and KERNEL flavor producers.
 *
 * Owns the context and parsed module for the entire lowering/serialization
 * lifetime, installs the shared dialect extensions and diagnostic collector,
 * and applies the flavor-aware target environment. Backend producers add their
 * KernelSpec-derived lowering and ABI passes to their own PassManager; they do
 * not recreate or specialize this common compiler state.
 */
class SpirvModuleCompiler {
 public:
  explicit SpirvModuleCompiler(const std::string& mlirModuleText);
  ~SpirvModuleCompiler();

  SpirvModuleCompiler(const SpirvModuleCompiler&) = delete;
  SpirvModuleCompiler& operator=(const SpirvModuleCompiler&) = delete;
  SpirvModuleCompiler(SpirvModuleCompiler&&) = delete;
  SpirvModuleCompiler& operator=(SpirvModuleCompiler&&) = delete;

  bool valid() const { return static_cast<bool>(module_); }
  mlir::MLIRContext& context() { return *context_; }
  mlir::OwningOpRef<mlir::ModuleOp>& module() { return module_; }
  const std::string& diagnostics() const { return diagnostics_; }

  bool setTargetProfile(const SpirvTargetProfile& profile);

  // The common upstream MLIR GPU-to-SPIR-V pipeline used by SHADER and KERNEL
  // producers. Backend-specific ABI/runtime passes remain at their existing
  // insertion points around these shared stages.
  static void addGpuOutliningPasses(mlir::PassManager& passes);
  static bool addGpuToSpirvPasses(
      mlir::PassManager& passes, bool use64BitIndex,
      const std::function<void(const std::string&)>& reportFailure);
  static void addSpirvLowerAbiPass(mlir::PassManager& passes);
  static void addSpirvUpdateVcePass(mlir::PassManager& passes);
  static void addSpirvAbiPasses(mlir::PassManager& passes);

  bool serialize(mlir::spirv::ModuleOp module, std::vector<uint32_t>& bytecode);

 private:
  // These raw pointers are explicitly owned. The module is erased first, then
  // the diagnostic handler is unregistered, then its context is destroyed.
  mlir::MLIRContext* context_ = nullptr;
  std::string diagnostics_;
  mlir::ScopedDiagnosticHandler* diagnosticHandler_ = nullptr;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_KERNELSPEC_SPIRVMODULECOMPILER_H
