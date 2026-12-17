/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>
#include <system/common.h>

#if defined(HAVE_LEVELZERO) && HAVE_LEVELZERO && defined(HAVE_MLIR) && HAVE_MLIR

#include <graph/levelzero/LevelZeroKernelProducer.h>

#include <graph/kernelspec/DeviceProfile.h>
#include <graph/levelzero/LevelZeroDeviceProfile.h>
#include <graph/kernelspec/LaneEngineNames.h>
#include <graph/kernelspec/SpirvModuleCompiler.h>
#include <graph/kernelspec/SpirvPassPipeline.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/SpirvRowDispatchLowering.h>
#include <graph/levelzero/LevelZeroOpLowerings.h>
// The lowering after emission (the "levelzero" lowering-ABI root) and its disk tier (ADR-0191 phase 2).
#include <graph/levelzero/LevelZeroSpirvDiskCache.h>
#include <graph/levelzero/LevelZeroSpirvLowering.h>
#include <helpers/ContentDigest.h>

#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/SPIRV/IR/SPIRVDialect.h>
#include <mlir/Pass/PassManager.h>
#include <array/NDArray.h>
#include <array/DataBuffer.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <utility>

namespace sd {
namespace graph {

LevelZeroKernelArtifact::LevelZeroKernelArtifact(
    ze_module_handle_t module, ze_kernel_handle_t kernel,
    std::vector<uint32_t> spirv)
    : module_(module), kernel_(kernel), spirv_(std::move(spirv)) {}

LevelZeroKernelArtifact::~LevelZeroKernelArtifact() {
  if (kernel_ != nullptr) {
    zeKernelDestroy(kernel_);
    kernel_ = nullptr;
  }
  if (module_ != nullptr) {
    zeModuleDestroy(module_);
    module_ = nullptr;
  }
}

namespace {

const char* storageElementSpelling(sd::DataType type) {
  if (type == sd::DataType::FLOAT8 || type == sd::DataType::FLOAT8_E5M2)
    return "i8";
  return kernelspec::mlirElementSpelling(type, /*asStorage=*/true);
}

bool appendType(std::vector<std::string>& types, sd::DataType type,
                int64_t elements, std::string& failure) {
  const char* element = storageElementSpelling(type);
  if (element == nullptr || *element == '\0') {
    failure = "Level Zero SPIR-V has no storage element for " +
              DataTypeUtils::asString(type);
    return false;
  }
  types.emplace_back(std::to_string(std::max<int64_t>(elements, 1)) + "x" +
                     element);
  return true;
}

// The element type is the KERNEL operand's: a storage-view operand reads the
// live array's bytes as an equal-width integer (SlotOperand::liveType), so the
// SPIR-V loads and stores raw bits and the backing element count is unchanged.
bool appendArrayType(std::vector<std::string>& types, NDArray* array,
                     const kernelspec::SlotOperand& operand,
                     const char* role, size_t index,
                     std::string& failure) {
  // The Level Zero chip's DataBuffers are host-only (special() is null): the
  // kernel argument is the replay handle's device mirror of this host buffer
  // (LevelZeroBufferMirrors), sized from the same getLenInBytes() below.
  if (array == nullptr || array->dataBuffer() == nullptr ||
      array->dataBuffer()->primary() == nullptr || array->sizeOfT() <= 0) {
    failure = std::string("Level Zero ") + role + " " +
              std::to_string(index) +
              " has no host data buffer to mirror";
    return false;
  }
  if (!kernelspec::operandBindsLive(operand, array->dataType())) {
    failure = std::string("Level Zero ") + role + " " +
              std::to_string(index) + " is " +
              DataTypeUtils::asString(array->dataType()) +
              " but the kernel operand is " +
              DataTypeUtils::asString(operand.type);
    return false;
  }
  const int64_t backingElements =
      static_cast<int64_t>(array->dataBuffer()->getLenInBytes() /
                           array->sizeOfT());
  return appendType(types, operand.type, std::max<int64_t>(backingElements, 1),
                    failure);
}

bool makeStageCarrier(const kernelspec::RowDispatch& dispatch,
                      size_t stageIndex, NDArray** inputs, int numInputs,
                      NDArray** outputs, int numOutputs,
                      std::string& carrier, std::string& failure) {
  carrier.clear();
  const kernelspec::KernelStages stages =
      kernelspec::dispatchStages(dispatch, levelZeroKernelLane());
  if (!stages.ok()) {
    failure = "Level Zero central stage plan rejected: " + stages.rejection;
    return false;
  }
  if (stageIndex >= stages.stages.size()) {
    failure = "Level Zero stage index exceeds the central stage plan";
    return false;
  }
  const kernelspec::DispatchKernel kernel =
      kernelspec::dispatchKernelOf(dispatch, levelZeroKernelLane());
  const size_t stateCount = dispatch.runtimeState.size();
  if (numInputs < 0 || numOutputs < 0 ||
      (numInputs > 0 && inputs == nullptr) ||
      (numOutputs > 0 && outputs == nullptr) ||
      kernel.inputs.size() != static_cast<size_t>(numInputs) + stateCount ||
      kernel.outputs.size() != static_cast<size_t>(numOutputs)) {
    failure = "Level Zero carrier operands do not match the central DispatchKernel ABI";
    return false;
  }
  std::vector<std::string> argumentTypes;
  argumentTypes.reserve(kernel.inputs.size() + kernel.outputs.size() +
                        stages.stages[stageIndex].scratch.size() + 1);
  for (int i = 0; i < numInputs; ++i)
    if (!appendArrayType(argumentTypes, inputs[i], kernel.inputs[static_cast<size_t>(i)], "input", i, failure))
      return false;
  for (size_t i = 0; i < stateCount; ++i) {
    const kernelspec::SlotOperand& state = dispatch.runtimeState[i];
    std::string shape;
    for (const LongType extent : state.shape) {
      if (!shape.empty()) shape += "x";
      shape += std::to_string(extent);
    }
    if (shape.empty()) shape = "1";
    const char* element = storageElementSpelling(state.type);
    if (element == nullptr || *element == '\0') {
      failure = "Level Zero SPIR-V has no storage element for runtime-state operand " +
                std::to_string(i);
      return false;
    }
    argumentTypes.push_back(shape + "x" + element);
  }
  for (int i = 0; i < numOutputs; ++i)
    if (!appendArrayType(argumentTypes, outputs[i], kernel.outputs[static_cast<size_t>(i)], "output", i, failure))
      return false;
  for (const int scratchIndex : stages.stages[stageIndex].scratch) {
    if (scratchIndex < 0 ||
        static_cast<size_t>(scratchIndex) >= stages.scratch.size()) {
      failure = "Level Zero stage references scratch outside the central stage plan";
      return false;
    }
    const kernelspec::KernelScratch& scratch =
        stages.scratch[static_cast<size_t>(scratchIndex)];
    if (!appendType(argumentTypes, scratch.type, scratch.elements, failure))
      return false;
  }
  const size_t offsetCount = kernel.inputs.size() + kernel.outputs.size();
  if (offsetCount == 0) {
    failure = "Level Zero central dispatch has no tensor offset-table arguments";
    return false;
  }
  argumentTypes.push_back(std::to_string(offsetCount) + "xi64");
  carrier = kernelspec::spirvRowDispatchCarrier(argumentTypes, "levelzero",
                                                stageIndex);
  if (carrier.empty()) {
    failure = "Level Zero carrier serialization failed";
    return false;
  }
  return true;
}

// Every SpirvTargetProfile field the lowering reads, one canonical line: the target half of the disk-cache key and the
// informational .meta record (the same fields levelZeroCompiledProgramIdentity hashes for the in-memory cache).
std::string targetProfileText(const kernelspec::SpirvTargetProfile& profile) {
  std::string text;
  text += "flavor=" + std::to_string(static_cast<unsigned>(profile.flavor));
  text += ";version=" + std::to_string(static_cast<unsigned>(profile.version));
  text += ";fp16=" + std::to_string(profile.fp16 ? 1 : 0);
  text += ";fp64=" + std::to_string(profile.fp64 ? 1 : 0);
  text += ";int8=" + std::to_string(profile.int8 ? 1 : 0);
  text += ";int16=" + std::to_string(profile.int16 ? 1 : 0);
  text += ";int64=" + std::to_string(profile.int64 ? 1 : 0);
  text += ";storage16=" + std::to_string(profile.storage16 ? 1 : 0);
  text += ";denormPreserveMask=" + std::to_string(static_cast<unsigned>(profile.denormPreserveMask));
  text += ";signedZeroInfNanPreserveMask=" + std::to_string(static_cast<unsigned>(profile.signedZeroInfNanPreserveMask));
  text += ";physicalStorageBufferAddresses=" + std::to_string(profile.physicalStorageBufferAddresses ? 1 : 0);
  text += ";use64BitKernelAddress=" + std::to_string(profile.use64BitKernelAddress ? 1 : 0);
  return text;
}

// The disk-cache key of one emitted stage (LevelZeroSpirvDiskCache): SHA-256 over a format word, the target profile
// and the emitted module text. Everything levelZeroLowerEmittedToSpirv reads is in it; the lowering itself is the
// lowering ABI the store gates on.
std::string emittedStageKey(const std::string& emittedModuleText, const std::string& profileText) {
  static const std::string kKeyFormat = "nd4j-levelzero-spirv-key-v1";
  ContentDigest digest;
  const auto field = [&digest](const std::string& value) {
    const uint64_t length = value.size();
    digest.update(&length, sizeof(length));
    digest.update(value.data(), value.size());
  };
  field(kKeyFormat);
  field(profileText);
  field(emittedModuleText);
  return digest.hexDigest();
}

// What the Level Zero lowering converts instead of declining (ADR-0160, ADR-0184, kernelspec::TypeLegalization); a bit
// is declared only where this lowering does the conversion, so admission and the build agree. FP64_SOFT_EXACT: a tier
// without hardware binary64 (Xe-LP, Xe-HPG) computes every DOUBLE EXACTLY -- the shared soft binary64 pass in
// levelZeroLowerEmittedToSpirv (LevelZeroSpirvLowering.cpp; graph/vulkan/VulkanSoftFloat64.cpp over
// kernelspec/SoftFloat64.h) rewrites each f64 value of the
// module to the i64 holding its IEEE pattern and each f64 operation to the integer arithmetic that returns native's
// bits, so the Float64 capability is never declared and a DOUBLE is never narrowed. Its pattern words need Int64, a base
// capability of the Kernel environment on every tier (applyLevelZeroDeviceFacts), so INT64_WORD_PAIR is not claimed:
// nothing here lowers a 64-bit integer to word pairs. INT8 / INT16 storage are base capabilities too, and BFLOAT16 is
// stored as its raw 16 bits by the shared BF16 lowering in levelZeroLowerEmittedToSpirv. FP16_WIDEN_NARROW: a target
// that holds no
// Float16 (profile.fp16 false -- no FP16 module flag, or a device-profile override that removes it) holds HALF as its
// UINT16 code, which rides the base 16-bit integer storage: the shared f16 form of that lowering, run by
// levelZeroLowerEmittedToSpirv
// with the central HALF compositions, so a HALF value is never narrowed and no f16 type reaches the SPIR-V conversion.
// DeviceProfile::legalizes grants it only where the profile lists no native HALF and holds UINT16.
[[maybe_unused]] const bool kLevelZeroTypeLegalizationsDeclared = kernelspec::registerEngineTypeLegalizations(
    kernelspec::kEngineLevelZero, kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP64_SOFT_EXACT) |
                                      kernelspec::typeLegalizationBit(kernelspec::TypeLegalization::FP16_WIDEN_NARROW));

}  // namespace

kernelspec::SpirvTargetProfile LevelZeroKernelProducer::targetProfileOf(
    const kernelspec::DeviceProfile& admitted, mlir::spirv::Version version) {
  kernelspec::SpirvTargetProfile profile;
  profile.flavor = kernelspec::SpirvFlavor::KERNEL;
  profile.version = version;
  profile.fp16 = admitted.fp16;
  // The hardware fact, never the legalized one: a device without binary64 holds no Float64 capability, and the
  // lowering's soft binary64 pass computes DOUBLE exactly on integer words instead of the module declaring it.
  profile.fp64 = admitted.fp64;
  profile.int8 = admitted.int8;
  // A 16-bit element in a buffer keeps its i16 type through the SPIR-V conversion, which needs the Int16 capability
  // (SpirvTargetProfile.cpp), so it follows the 16-bit storage fact.
  profile.int16 = admitted.storage16;
  profile.int64 = admitted.int64;
  profile.storage16 = admitted.storage16;
  profile.use64BitKernelAddress = true;
  // The float-controls masks (bit 0x1 f16, 0x2 f32, 0x4 f64) the shared legalization gates and the execution modes
  // read (addSpirvLegalizationPasses, kernelspec::addSpirvFloatControlsExecutionModes; ADR-0191 phase 7). The canonical
  // tier's FloatEnvironment is built from the reported per-width DENORM / INF_NAN module flags alone
  // (DeviceClassFacts.cpp, levelZeroDeviceProfile): nothing in it is a legalized fact, unlike Vulkan's, whose environment
  // already counts the subnormal passes. It folds the hardware widths into one fact, so a width is called preserved
  // only when every hardware width is: a flushing width then takes the exact software arm at every width, never the
  // reverse. Only hardware widths carry a bit (a soft f64 never flushes).
  const uint8_t hardwareWidths = kernelspec::spirvHardwareFloatWidths(profile);
  const kernelspec::FloatEnvironment& environment = admitted.floatEnvironment;
  profile.denormPreserveMask = environment.arithmeticPreservesSubnormals ? hardwareWidths : 0;
  profile.signedZeroInfNanPreserveMask =
      environment.preservesSignedZero && environment.preservesInfNan ? hardwareWidths : 0;
  return profile;
}

std::optional<mlir::spirv::Version> LevelZeroKernelProducer::spirvVersionOf(uint32_t spirvVersionSupported,
                                                                            std::string& failure) {
  failure.clear();
  if (spirvVersionSupported == 0) {
    failure = "the device reports spirvVersionSupported=0, so it accepts no SPIR-V; this producer loads "
              "ZE_MODULE_FORMAT_IL_SPIRV only";
    return std::nullopt;
  }
  const std::string spelled = "v" + std::to_string(ZE_MAJOR_VERSION(spirvVersionSupported)) + "." +
                              std::to_string(ZE_MINOR_VERSION(spirvVersionSupported));
  // MLIR's own spelling of its SPIR-V versions ("v1.0" .. "v1.6"), so a version it does not name is refused rather than
  // rounded to a neighbour.
  const std::optional<mlir::spirv::Version> version = mlir::spirv::symbolizeVersion(spelled);
  if (!version.has_value()) {
    failure = "the device accepts SPIR-V " + spelled.substr(1) + ", a version this build's MLIR has no target for";
    return std::nullopt;
  }
  return version;
}

std::string LevelZeroKernelProducer::measureTargetProfile(ze_device_handle_t device, kernelspec::DeviceProfile* admitted,
                                                          kernelspec::SpirvTargetProfile* profile) {
  if (device == nullptr) return "measureTargetProfile: no ze_device_handle_t given";
  kernelspec::DeviceProfile canonical;
  const std::string undescribed = levelZeroDeviceProfile(device, &canonical);
  if (!undescribed.empty()) return undescribed;

  ze_device_module_properties_t moduleProps{};
  moduleProps.stype = ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES;
  const ze_result_t queried = zeDeviceGetModuleProperties(device, &moduleProps);
  if (queried != ZE_RESULT_SUCCESS) {
    char code[32];
    std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(queried));
    return std::string("zeDeviceGetModuleProperties failed (ze_result_t=") + code + ")";
  }

  std::string unresolved;
  const std::optional<mlir::spirv::Version> version = spirvVersionOf(moduleProps.spirvVersionSupported, unresolved);
  if (!version.has_value()) return unresolved;

  *profile = targetProfileOf(canonical, *version);
  *admitted = canonical;
  return "";
}

bool LevelZeroKernelProducer::buildStageCarrier(
    const kernelspec::RowDispatch& dispatch, size_t stage,
    NDArray** inputs, int numInputs, NDArray** outputs, int numOutputs,
    std::string& carrierText, std::string& failure) {
  failure.clear();
  return makeStageCarrier(dispatch, stage, inputs, numInputs, outputs,
                          numOutputs, carrierText, failure);
}

LevelZeroKernelArtifact* LevelZeroKernelProducer::compileAndLoad(
    ze_context_handle_t context, ze_device_handle_t device,
    const std::string& carrierText,
    const kernelspec::RowDispatch& dispatch, size_t stage,
    const kernelspec::SpirvTargetProfile& profile,
    std::string& failure) {
  failure.clear();
  if (context == nullptr || device == nullptr) {
    failure = "Level Zero compilation requires a live context and device";
    return nullptr;
  }
  if (profile.flavor != kernelspec::SpirvFlavor::KERNEL) {
    failure = "Level Zero producer requires an explicit KERNEL-flavor SPIR-V profile";
    return nullptr;
  }
  if (!dispatch.hasProgram()) {
    failure = "Level Zero producer requires a central KernelSpec program";
    return nullptr;
  }

  if (carrierText.empty()) {
    failure = "Level Zero producer received an empty carrier";
    return nullptr;
  }
  kernelspec::SpirvModuleCompiler compiler(carrierText);
  if (!compiler.valid()) {
    failure = "MLIR parse failed: " + compiler.diagnostics();
    return nullptr;
  }
  if (!compiler.setTargetProfile(profile)) {
    failure = "Level Zero KERNEL-flavor target profile could not be applied";
    return nullptr;
  }

  // Emission: the central stage program written into the carrier. Its text is the disk-cache key's content -- every
  // answer the dispatch and the emitter read is in it (ADR-0192 section 4, "Scope").
  mlir::PassManager emission(&compiler.context());
  emission.addPass(createLevelZeroOpLoweringPass(dispatch, stage));
  if (mlir::failed(emission.run(*compiler.module()))) {
    failure = "Level Zero op lowering failed";
    if (!compiler.diagnostics().empty()) failure += ": " + compiler.diagnostics();
    return nullptr;
  }
  std::string emitted;
  {
    llvm::raw_string_ostream os(emitted);
    compiler.module()->print(os);
    os.flush();
  }

  // The lowering after emission (LevelZeroSpirvLowering.cpp, the "levelzero" lowering-ABI root): from the disk tier
  // when this text was lowered before under this lowering ABI, else lowered here from the same text and stored.
  const std::string profileText = targetProfileText(profile);
  const std::string key = emittedStageKey(emitted, profileText);
  std::vector<uint32_t> bytecode;
  std::string entryPoint;
  if (!LevelZeroSpirvDiskCache::load(key, bytecode, entryPoint)) {
    LevelZeroSpirvModule lowered = levelZeroLowerEmittedToSpirv(emitted, profile);
    if (!lowered.ok()) {
      failure = lowered.failure.empty() ? std::string("Level Zero lowering produced no SPIR-V") : lowered.failure;
      return nullptr;
    }
    LevelZeroSpirvDiskCache::store(key, dispatch.row != nullptr ? dispatch.row->name : std::string(), lowered.words,
                                   lowered.entryPoint, profileText);
    bytecode = std::move(lowered.words);
    entryPoint = std::move(lowered.entryPoint);
  }

  ze_module_desc_t moduleDesc = {};
  moduleDesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  moduleDesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
  moduleDesc.inputSize = bytecode.size() * sizeof(uint32_t);
  moduleDesc.pInputModule = reinterpret_cast<const uint8_t*>(bytecode.data());
  ze_module_handle_t module = nullptr;
  ze_module_build_log_handle_t buildLog = nullptr;
  const ze_result_t moduleResult =
      zeModuleCreate(context, device, &moduleDesc, &module, &buildLog);
  if (buildLog != nullptr) {
    size_t logBytes = 0;
    if (zeModuleBuildLogGetString(buildLog, &logBytes, nullptr) == ZE_RESULT_SUCCESS &&
        logBytes > 1) {
      std::vector<char> log(logBytes, '\0');
      if (zeModuleBuildLogGetString(buildLog, &logBytes, log.data()) == ZE_RESULT_SUCCESS)
        failure.assign(log.data());
    }
    zeModuleBuildLogDestroy(buildLog);
  }
  if (moduleResult != ZE_RESULT_SUCCESS || module == nullptr) {
    char code[32];
    std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(moduleResult));
    const std::string detail = failure;
    failure = "zeModuleCreate(IL_SPIRV) failed with " + std::string(code);
    if (!detail.empty()) failure += ": " + detail;
    if (module != nullptr) zeModuleDestroy(module);
    return nullptr;
  }

  ze_kernel_desc_t kernelDesc = {};
  kernelDesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  kernelDesc.pKernelName = entryPoint.c_str();
  ze_kernel_handle_t kernel = nullptr;
  const ze_result_t kernelResult = zeKernelCreate(module, &kernelDesc, &kernel);
  if (kernelResult != ZE_RESULT_SUCCESS || kernel == nullptr) {
    char code[32];
    std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(kernelResult));
    failure = "zeKernelCreate('" + entryPoint + "') failed with " + code;
    if (kernel != nullptr) zeKernelDestroy(kernel);
    zeModuleDestroy(module);
    return nullptr;
  }

  try {
    return new LevelZeroKernelArtifact(module, kernel, std::move(bytecode));
  } catch (...) {
    zeKernelDestroy(kernel);
    zeModuleDestroy(module);
    throw;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_LEVELZERO && HAVE_MLIR
