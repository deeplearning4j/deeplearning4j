/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/levelzero/LevelZeroSpirvLowering.h>

#include <graph/kernelspec/SpirvModuleCompiler.h>
#include <graph/kernelspec/SpirvPassPipeline.h>
// The shared SPIR-V legalization sequence (addSpirvLegalizationPasses, ADR-0191 phase 7): the one definition Vulkan
// and this chip both lower DOUBLE, 64-bit integers, bf16, HALF and flushed subnormals through (VulkanSoftFloat64.cpp).
#include <graph/vulkan/VulkanOpLowerings.h>

#include <mlir/Dialect/GPU/IR/GPUDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVOps.h>
#include <mlir/Pass/PassManager.h>
#include <mlir/Transforms/Passes.h>

#include <utility>

namespace sd {
namespace graph {

LevelZeroSpirvModule levelZeroLowerEmittedToSpirv(const std::string& emittedModuleText,
                                                  const kernelspec::SpirvTargetProfile& profile) {
  LevelZeroSpirvModule result;
  if (profile.flavor != kernelspec::SpirvFlavor::KERNEL) {
    result.failure = "Level Zero lowering requires an explicit KERNEL-flavor SPIR-V profile";
    return result;
  }
  if (emittedModuleText.empty()) {
    result.failure = "Level Zero lowering received an empty emitted module";
    return result;
  }
  kernelspec::SpirvModuleCompiler compiler(emittedModuleText);
  if (!compiler.valid()) {
    result.failure = "MLIR parse of the emitted Level Zero module failed: " + compiler.diagnostics();
    return result;
  }
  // The emitted text already carries the target environment the op lowering ran under; setting it again from the
  // same profile (part of the key) states it explicitly rather than trusting the text.
  if (!compiler.setTargetProfile(profile)) {
    result.failure = "Level Zero KERNEL-flavor target profile could not be applied";
    return result;
  }

  mlir::PassManager passes(&compiler.context());
  passes.addPass(mlir::createCanonicalizerPass());
  passes.addPass(mlir::createCSEPass());
  // Legalization (ADR-0191 phase 7): the one sequence Vulkan's SHADER pipeline runs too, decided by the KERNEL-flavor
  // profile alone (addSpirvLegalizationPasses, graph/vulkan/VulkanOpLowerings.h):
  //   - without Float64 (the Xe-LP and Xe-HPG tiers) the f64 math OpenCL.std has no soft form for is expanded into
  //     arithmetic and every f64 value is computed EXACTLY on integer words (FP64_SOFT_EXACT, ADR-0184), before the
  //     passes that lower memref types to SPIR-V (an f64 buffer would already need the Float64 capability after them);
  //   - without Int64 every 64-bit integer is its (low, high) 32-bit word pair;
  //   - bf16 (a module that carries it) and HALF without Float16 are stored as raw 16-bit codes, f32 compute;
  //   - each width whose subnormals the device flushes gets the uniform-subnormal arithmetic, and the FLOAT32 <->
  //     DOUBLE and HALF <-> FLOAT32 conversions their exact legalization unless the device preserves them.
  // The float-controls masks come from the admitted tier's FloatEnvironment (LevelZeroKernelProducer::targetProfileOf).
  // A tier whose profile needs none of these passes runs none of them: its kernels are unchanged.
  SpirvLegalizationStage legalization;
  legalization.producer = "Level Zero";
  legalization.cleanup = [](mlir::OpPassManager& stagePm, const char*) {
    stagePm.addPass(mlir::createCanonicalizerPass());
    stagePm.addPass(mlir::createCSEPass());
    return true;
  };
  if (!addSpirvLegalizationPasses(passes, *compiler.module(), profile, legalization)) {
    result.failure = "Level Zero SPIR-V legalization passes could not be added";
    return result;
  }
  // ADR-0160 Section 3: the same flavor-agnostic rank-0/all-zero-stride view-offset fix Vulkan's SHADER pipeline runs
  // at this exact position -- a generic MemRefType -> SPIR-V conversion defect, not a Vulkan-specific one, so this is
  // the same compiled pass, not a copy.
  passes.addPass(kernelspec::createSpirvRankZeroViewOffsetPass());
  kernelspec::SpirvModuleCompiler::addGpuOutliningPasses(passes);
  // The KERNEL-flavor half of the same shared entry-point-ABI step Vulkan's SHADER pipeline runs immediately after
  // outlining: stamps an empty-workgroup-size EntryPointABI only, no per-argument InterfaceVarABI (SpirvFlavor.h's
  // spirvFlavorNeedsInterfaceVarAbi / spirvFlavorWorkgroupSizeIsCompileTimeConstant are both false for KERNEL; see
  // SpirvPassPipeline.h's addSpirvEntryPointAbiPass doc comment).
  kernelspec::addSpirvEntryPointAbiPass(passes, kernelspec::SpirvFlavor::KERNEL);
  std::string optionFailure;
  if (!kernelspec::SpirvModuleCompiler::addGpuToSpirvPasses(
          passes, profile.use64BitKernelAddress,
          [&optionFailure](const std::string& message) { optionFailure = message; })) {
    result.failure = "GPU-to-SPIR-V pass option rejected: " + optionFailure;
    return result;
  }
  kernelspec::SpirvModuleCompiler::addSpirvAbiPasses(passes);
  passes.addPass(mlir::createCanonicalizerPass());
  passes.addPass(mlir::createCSEPass());

  if (mlir::failed(passes.run(*compiler.module()))) {
    result.failure = "Level Zero KERNEL-flavor MLIR-to-SPIR-V pipeline failed";
    if (!compiler.diagnostics().empty()) result.failure += ": " + compiler.diagnostics();
    return result;
  }

  mlir::spirv::ModuleOp spirvModule;
  size_t spirvModuleCount = 0;
  compiler.module()->walk([&](mlir::spirv::ModuleOp candidate) {
    ++spirvModuleCount;
    if (spirvModuleCount == 1) spirvModule = candidate;
  });
  if (spirvModuleCount != 1 || !spirvModule) {
    result.failure = "Level Zero producer requires exactly one lowered SPIR-V kernel module; found " +
                     std::to_string(spirvModuleCount);
    return result;
  }

  // Resolve the entry point from the SPIR-V module produced by MLIR. The loader name is never guessed from a
  // vendor/device profile.
  std::string entryPoint;
  size_t entryPointCount = 0;
  spirvModule.walk([&](mlir::spirv::EntryPointOp entry) {
    ++entryPointCount;
    entryPoint = entry.getFn().str();
  });
  if (entryPointCount != 1 || entryPoint.empty()) {
    result.failure = "lowered SPIR-V requires exactly one named entry point; found " + std::to_string(entryPointCount);
    return result;
  }

  // The float contract Vulkan's producer serializes too (SpirvPassPipeline.h): every float FAdd / FSub / FMul / FDiv /
  // Fma is NoContraction (native is built with -ffp-contract=off; fdlibm hi/lo reductions and TwoSum residuals need
  // separately rounded operations, which a driver may otherwise contract), and each float width the kernel uses and
  // the device preserves declares its DenormPreserve / SignedZeroInfNanPreserve execution mode.
  kernelspec::decorateSpirvNoContraction(spirvModule);
  if (!kernelspec::addSpirvFloatControlsExecutionModes(spirvModule, profile)) {
    result.failure = "SPIR-V float-controls execution modes could not be declared (no vce_triple, or an entry point "
                     "names no function)";
    return result;
  }

  std::vector<uint32_t> words;
  if (!compiler.serialize(spirvModule, words)) {
    result.failure = "SPIR-V serialization failed";
    if (!compiler.diagnostics().empty()) result.failure += ": " + compiler.diagnostics();
    return result;
  }
  result.words = std::move(words);
  result.entryPoint = std::move(entryPoint);
  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO && HAVE_MLIR
