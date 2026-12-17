/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
#ifndef LIBND4J_LEVELZERO_KERNEL_PRODUCER_H
#define LIBND4J_LEVELZERO_KERNEL_PRODUCER_H

#include <config.h>
#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/SpirvTargetProfile.h>
#include <level_zero/ze_api.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sd {
class NDArray;
namespace graph {

/** Owns the Level Zero module and kernel produced from one shared SPIR-V stage. */
class LevelZeroKernelArtifact {
 public:
  ~LevelZeroKernelArtifact();

  LevelZeroKernelArtifact(const LevelZeroKernelArtifact&) = delete;
  LevelZeroKernelArtifact& operator=(const LevelZeroKernelArtifact&) = delete;

  ze_kernel_handle_t kernel() const { return kernel_; }
  ze_module_handle_t module() const { return module_; }
  const std::vector<uint32_t>& spirv() const { return spirv_; }

 private:
  friend class LevelZeroKernelProducer;
  LevelZeroKernelArtifact(ze_module_handle_t module, ze_kernel_handle_t kernel,
                          std::vector<uint32_t> spirv);

  ze_module_handle_t module_ = nullptr;
  ze_kernel_handle_t kernel_ = nullptr;
  std::vector<uint32_t> spirv_;
};

/**
 * Compiles one central RowDispatch stage with the shared flavor-aware MLIR
 * compiler and loads its SPIR-V through the Level Zero IL loader. The caller
 * must supply an explicitly measured, verified KERNEL-flavor target profile;
 * stage argument types come from the central DispatchKernel/KernelStages and
 * the entry point is read from the compiler-produced SPIR-V module.
 */
class LevelZeroKernelProducer {
 public:
  // The KERNEL-flavor SPIR-V target description of an admitted Level Zero device profile (a canonical tier, or a
  // measured device classified into one: levelZeroDeviceProfile): every numeric capability the module may declare is
  // the profile's own fact, so the lowering and admission read one source. `fp64` is the HARDWARE fact: a profile
  // without it yields a target environment with no Float64 capability, where compileAndLoad's soft binary64 pass
  // computes DOUBLE exactly on integer words (the engine's FP64_SOFT_EXACT legalization). `version` is the
  // SPIR-V version the device's compiler accepts (the module's own stated IL target); the 64-bit physical addressing
  // is every real Level Zero device's.
  static kernelspec::SpirvTargetProfile targetProfileOf(const kernelspec::DeviceProfile& admitted,
                                                        mlir::spirv::Version version);

  // The target version a device's SPIR-V acceptance resolves to. `spirvVersionSupported` is
  // ze_device_module_properties_t::spirvVersionSupported: Level Zero reports the MAXIMUM SPIR-V version the device's
  // IL compiler accepts as ZE_MAJOR_VERSION << 16 | ZE_MINOR_VERSION, and zero when it accepts no SPIR-V. The result
  // is the mlir::spirv::Version of that exact version; when the device accepts no SPIR-V, or names a version this
  // build's MLIR has no version for, the result is empty and `failure` says which. Nothing is rounded or defaulted.
  static std::optional<mlir::spirv::Version> spirvVersionOf(uint32_t spirvVersionSupported, std::string& failure);

  // The receipt a replay handle binds for ONE live device, measured and never assumed: `admitted` is the canonical
  // profile the device is classified into (levelZeroDeviceProfile) and `profile` is targetProfileOf(admitted, the
  // SPIR-V version the device reports accepting). Empty when both are set; otherwise the measurement that failed,
  // named (a failed property query with its ze_result_t, a device below the lowest canonical tier, a device that
  // accepts no SPIR-V or a version this build cannot target).
  static std::string measureTargetProfile(ze_device_handle_t device, kernelspec::DeviceProfile* admitted,
                                          kernelspec::SpirvTargetProfile* profile);

  static bool buildStageCarrier(
      const kernelspec::RowDispatch& dispatch, size_t stage,
      NDArray** inputs, int numInputs, NDArray** outputs, int numOutputs,
      std::string& carrierText, std::string& failure);

  // Returns an owned artifact; the caller must transfer it to a replay handle
  // or delete it while its Level Zero context remains alive.
  static LevelZeroKernelArtifact* compileAndLoad(
      ze_context_handle_t context, ze_device_handle_t device,
      const std::string& carrierText,
      const kernelspec::RowDispatch& dispatch, size_t stage,
      const kernelspec::SpirvTargetProfile& profile,
      std::string& failure);
};

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO && HAVE_MLIR
#endif  // LIBND4J_LEVELZERO_KERNEL_PRODUCER_H
