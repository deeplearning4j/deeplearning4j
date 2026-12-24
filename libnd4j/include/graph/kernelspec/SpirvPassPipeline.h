/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_KERNELSPEC_SPIRVPASSPIPELINE_H
#define LIBND4J_KERNELSPEC_SPIRVPASSPIPELINE_H

#include <config.h>

// ADR-0160 Section 3: the SPIR-V MLIR passes genuinely shared by every
// SpirvFlavor, extracted out of VulkanPipelineCache.cpp's own
// mlirToSpirvFromCaps so the Level Zero KERNEL-flavor producer
// (LevelZeroKernelProducer::compileAndLoad) uses the SAME compiled code
// Vulkan's SHADER producer uses -- never a per-backend copy. Passes that are
// genuinely SHADER-only (push-constant/physical-storage-buffer interface
// shaping, descriptor-set ABI derivation from Vulkan's own binding model, the
// GLSL.std.450 f64/erf/erfc/trunc math-gap expansion) stay exactly where they
// are in VulkanPipelineCache.cpp: sharing code that answers a
// flavor-specific question would just be a different kind of per-backend
// copy, not a fix for one. See each function's own doc comment for the
// flavor reasoning and the SpirvFlavor.h predicates it is built from.

#if defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/SpirvFlavor.h>
#include <graph/kernelspec/SpirvTargetProfile.h>

#include <mlir/Pass/PassManager.h>

#include <cstdint>
#include <memory>

namespace mlir {
class Operation;
class Pass;
namespace spirv {
class ModuleOp;
}  // namespace spirv
}  // namespace mlir

namespace sd {
namespace kernelspec {

// MLIR's generic MemRefType -> SPIR-V conversion drops the layout offset of
// a rank-0 memref (it sizes the storage as one element and always indexes
// element zero) and mis-sizes an all-zero-stride broadcast view the same
// way; the rank-1 conversion honours an offset correctly. This is a defect
// in the upstream MemRefToSPIRV conversion both SpirvFlavor::SHADER and
// SpirvFlavor::KERNEL route through identically via addGpuToSpirvPasses
// (mlir::createConvertGPUToSPIRVPass's own mapMemorySpace step) -- it has
// nothing to do with Shader vs Kernel execution model, addressing model or
// storage class, and contains zero Vulkan/Level-Zero API calls. Giving every
// offset rank-0 (or all-zero-stride) memref argument a static unit dimension
// before outlining fixes it for both flavors with the one implementation.
// Insert immediately before addGpuOutliningPasses, the same position
// Vulkan's own pipeline already used for this pass before this extraction.
std::unique_ptr<mlir::Pass> createSpirvRankZeroViewOffsetPass();

// Attaches the mlir::spirv::EntryPointABI attribute every outlined GPU
// kernel function needs before addGpuToSpirvPasses's mandatory
// GPUFuncOpConversion runs -- and, for SHADER only, the per-argument
// InterfaceVarABI (descriptor set/binding/storage class) attribute Vulkan's
// own binding model requires. Insert immediately after addGpuOutliningPasses
// and before addGpuToSpirvPasses, the position Vulkan's own pipeline already
// used for this step before this extraction.
//
// SHADER derives a real compile-time workgroup size from the outlined
// gpu.launch_func's constant block size (a Vulkan dispatch has no per-launch
// group-size call) and a per-argument descriptor binding/storage class/
// push-constant classification from the launch's captured operands --
// exactly VulkanPipelineCache.cpp's pre-extraction VulkanAttachSPIRVEntryPointABIPass,
// moved here unchanged.
//
// KERNEL stamps every outlined kernel gpu.func with an EMPTY-workgroup-size
// EntryPointABI attribute only, and attaches no InterfaceVarABI at all:
// spirvFlavorNeedsInterfaceVarAbi(KERNEL) and
// spirvFlavorWorkgroupSizeIsCompileTimeConstant(KERNEL) (SpirvFlavor.h) are
// both false -- spirv::needsInterfaceVarABIAttrs(targetEnv) answers false
// for Capability::Kernel upstream, so GPUToSPIRVPass's own mapMemorySpace
// step already resolves every buffer argument's storage class to
// CrossWorkgroup without an explicit interface attribute, and Level Zero
// sets the real group size per launch at commit time
// (zeKernelSetGroupSize, LevelZeroReplayHandle::commitPendingCommands), not
// at compile time. The empty attribute still has to be stamped: the
// mandatory GPUFuncOpConversion pattern looks it up unconditionally and
// fails the conversion if it is absent.
void addSpirvEntryPointAbiPass(mlir::PassManager& passes, SpirvFlavor flavor);

// ADR-0191 phase 7: the float-legalization questions every SPIR-V producer (Vulkan SHADER, Level Zero KERNEL) asks
// of its target profile, answered once. The masks are the RAW float-controls bits (0x1 f16, 0x2 f32, 0x4 f64) the
// profile carries: a device that preserves a width needs no legalization pass for it, and a width it flushes gets
// the exact software arm.

// The shared arith-level conversion legalizations (one pass each, no per-op or per-backend formula), run by
// addSpirvLegalizationPasses (graph/vulkan/VulkanOpLowerings.h):
//   - f32 -> f64 widen and f64 -> f32 narrow of the zero / subnormal class, exactly (impl/MlirFloatWiden.cpp);
//   - HALF <-> FLOAT32 subnormal / NaN legs, exactly (impl/MlirHalfWiden.cpp).
std::unique_ptr<mlir::Pass> createF32F64SubnormalWidenPass();
std::unique_ptr<mlir::Pass> createF16F32SubnormalWidenPass();

// The float widths the target computes in hardware: f32 always, f16 with Float16, f64 with Float64 (without it every
// f64 value is the soft binary64 pass's integer arithmetic, which never flushes).
uint8_t spirvHardwareFloatWidths(const SpirvTargetProfile& profile);

// Float widths whose subnormals are preserved either by driver-declared DenormPreserve
// or by live hardware probe (bits 0/1/2 = 16/32/64).
uint8_t spirvEffectiveDenormPreserveMask(const SpirvTargetProfile& profile);

// The hardware widths whose subnormals the target does not preserve: the widths the shared subnormal-arithmetic pass
// legalizes. 0 when every hardware width preserves them.
uint8_t spirvFlushingFloatWidths(const SpirvTargetProfile& profile);

// Whether HALF is held natively: a kernel can name an f16 and read / write it in a buffer. SHADER also needs 16-bit
// storage access for that; KERNEL's physical CrossWorkgroup pointers need only Float16 (SpirvTargetProfile.cpp).
bool spirvNativeHalfStorage(const SpirvTargetProfile& profile);

// Whether both HALF <-> FLOAT32 conversion legs are exact in hardware: f16 and f32 subnormals preserved and f16
// infinities / NaNs (signed zero included) preserved. Otherwise the shared f16 <-> f32 widen pass legalizes them.
bool spirvHalfConversionNativeExact(const SpirvTargetProfile& profile);

// The one bit mover the bf16 / half software lowerings (mlir/passes/BFloat16Storage.h) take: a gpu.shuffle only moves
// the bits of its operand.
bool spirvSubgroupBitMover(mlir::Operation* op);

// Decorates every scalar or vector float FAdd / FSub / FMul / FDiv / GL.Fma of `module` NoContraction. Native is built
// with -ffp-contract=off and SpirvFlavor's fmaPolicy is SEPARATE, so no implicit contraction is part of the contract
// at any width; on an explicit fma the decoration keeps ONE rounded fused operation. Marking only some locations made
// a shared composition's rounding depend on its caller, so every such operation is marked.
void decorateSpirvNoContraction(mlir::spirv::ModuleOp module);

// Rewrites every spirv.LogicalNotEqual and spirv.LogicalEqual in `module` into
// spirv.LogicalNot / spirv.LogicalAnd / spirv.LogicalOr. MLIR's arith-to-spirv
// lowers `arith.xori %b, true : i1` to `spirv.LogicalNotEqual %b, true`, which
// ARM Mali-G715 Vulkan drivers (e.g. driver 0xd803000) miscompile to `false`
// when `%b` is a compound boolean such as `OpLogicalOr` (breaking `!masked(x)`
// in token_sample, token_sample_probabilities, and sampling_penalties). Run
// after final canonicalisation and before serialization.
void rewriteSpirvLogicalEquality(mlir::spirv::ModuleOp module);

// Declares, on every entry point of `module`, the DenormPreserve / SignedZeroInfNanPreserve execution modes of each
// float width the module uses and the profile preserves, and adds the capabilities (and SPV_KHR_float_controls before
// SPIR-V 1.4) to the module's vce_triple. Run after UpdateVCE, before serialization. Returns false when the module has
// no vce_triple or an entry point names no function.
bool addSpirvFloatControlsExecutionModes(mlir::spirv::ModuleOp module, const SpirvTargetProfile& profile);

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLIR
#endif  // LIBND4J_KERNELSPEC_SPIRVPASSPIPELINE_H
