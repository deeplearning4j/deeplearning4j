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

#if HAVE_NNAPI

#include <config.h>
#include <array/DataTypeUtils.h>
#include <graph/cpu/NnapiGraphBackend.h>
#include <graph/cpu/NnapiKernelExprLane.h>
#include <graph/GraphBackendCommon.h>
#include <graph/RandomGeneratorDeviceState.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/ReplayCacheManager.h>
#include <graph/kernelspec/DeviceClassFacts.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/NnapiElements.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/kernelspec/IndexMovement.h>
#include <graph/dispatch/IndexReadSlot.h>
#include <graph/kernelspec/ProgramIdioms.h>
#include <graph/kernelspec/CalibratedContraction.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <graph/dispatch/RuntimeStateStaging.h>
#include <graph/kernelspec/VendorDeviceApis.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/NativeRegionStaging.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <execution/LaunchContext.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <array/NDArrayFactory.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <system/Environment.h>
#include <types/float16.h>

#include <android/NeuralNetworks.h>
#include <sys/system_properties.h>
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>

namespace sd {
namespace graph {

// ─── Helpers ────────────────────────────────────────────────────────────────

static int getAndroidApiLevel() {
  char value[PROP_VALUE_MAX] = {};
  __system_property_get("ro.build.version.sdk", value);
  return atoi(value);
}

#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
static int createAndroidSharedMemoryFd(const char* name, size_t size) {
  using ASharedMemoryCreateFn = int (*)(const char*, size_t);
  static ASharedMemoryCreateFn createFn = nullptr;
  static std::once_flag resolveOnce;
  std::call_once(resolveOnce, []() {
    void* handle = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (handle != nullptr) {
      createFn = reinterpret_cast<ASharedMemoryCreateFn>(
          dlsym(handle, "ASharedMemory_create"));
    }
  });
  if (createFn == nullptr) return -1;
  return createFn(name, size);
}
#endif

static const char* nnapiStatusName(int status) {
  switch (status) {
    case 0: return "ANEURALNETWORKS_NO_ERROR";
    case 1: return "ANEURALNETWORKS_OUT_OF_MEMORY";
    case 2: return "ANEURALNETWORKS_INCOMPLETE";
    case 3: return "ANEURALNETWORKS_UNEXPECTED_NULL";
    case 4: return "ANEURALNETWORKS_BAD_DATA";
    case 5: return "ANEURALNETWORKS_OP_FAILED";
    case 6: return "ANEURALNETWORKS_BAD_STATE";
    case 7: return "ANEURALNETWORKS_UNMAPPABLE";
    case 8: return "ANEURALNETWORKS_OUTPUT_INSUFFICIENT_SIZE";
    case 9: return "ANEURALNETWORKS_UNAVAILABLE_DEVICE";
    case 10: return "ANEURALNETWORKS_MISSED_DEADLINE_TRANSIENT";
    case 11: return "ANEURALNETWORKS_MISSED_DEADLINE_PERSISTENT";
    case 12: return "ANEURALNETWORKS_RESOURCE_EXHAUSTED_TRANSIENT";
    case 13: return "ANEURALNETWORKS_RESOURCE_EXHAUSTED_PERSISTENT";
    case 14: return "ANEURALNETWORKS_DEAD_OBJECT";
    default: return "ANEURALNETWORKS_UNKNOWN_STATUS";
  }
}

static Status nnapiFailure(int startSlot, int endSlot, const char* device,
                           const std::string& detail) {
  const std::string message =
      detail + " [NNAPI device=" + (device != nullptr ? device : "nnapi-default") +
      ", seg=" + std::to_string(startSlot) + "-" +
      std::to_string(endSlot) + ", DSP status=KERNEL_FAILURE (50)]";
  auto* errorReference = LaunchContext::defaultContext()->errorReference();
  errorReference->setErrorCode(static_cast<int>(Status::KERNEL_FAILURE));
  errorReference->setErrorMessage(message);
  DSP_DIAG(EXECUTE, "%s", message.c_str());
  return Status::KERNEL_FAILURE;
}

static Status nnapiApiFailure(int startSlot, int endSlot, const char* device,
                              const char* api, int status) {
  return nnapiFailure(
      startSlot, endSlot, device,
      std::string(api) + " returned " + nnapiStatusName(status) + " (" +
          std::to_string(status) + ")");
}

// graph::isDenseCOrderOperand (graph/NativeRegionStaging.h): the one shared
// "is this NDArray's buffer already a dense C-order host buffer" predicate
// every graph-partition backend's contiguity check (oneDNN Graph, OpenVINO,
// ACL, this file) reads, instead of a private copy of
// vendorTensorLayoutOf(*arr).isDenseC() -- not shape::strideDescendingCAscendingF
// directly: that strict predicate requires every axis's stride to match its
// expected value even when the axis extent is 1, where no element order can
// actually disagree; isDenseC ignores size-1 axes exactly the way the other
// vendor layout checks (cuDNN, MPS, Accelerate) already do.
static bool isDenseCOrder(NDArray* arr) { return isDenseCOrderOperand(arr); }

// NNAPI vendor compilation is synchronous on Android. Keep admission bounded
// so a large transformer graph cannot monopolize the runtime until the IPC
// watchdog kills the worker. Larger graphs must be split or explicitly replayed.
// 32 keeps individual vendor compilations small enough for the Tensor G3 deadline
// while still allowing useful arithmetic islands to remain on the accelerator.
static constexpr int kMaxNnapiSegmentOps = 32;
static constexpr size_t kNnapiOutputGuardBytes = 256;
static constexpr uint8_t kNnapiOutputGuardValue = 0xa5;
static constexpr size_t kNnapiCacheTokenBytes = 32;
static_assert(kNnapiCacheTokenBytes == ANEURALNETWORKS_BYTE_SIZE_OF_CACHE_TOKEN,
              "NNAPI cache token ABI changed");
static constexpr const char* kTensorG3Q4LoweringAbi =
    "nnapi-q4k-conv-v14-finalized-per-op-calibration";
static constexpr const char* kDirectNnapiLoweringAbi =
    "nnapi-direct-v3-canonical-runtime-api-mapping";

// The NNAPI cache token's raw 32 bytes, read back from the shared central
// digest (kernelspec::ContentDigest256, CalibratedContraction.h) rather than
// a backend-local duplicate of the same FNV-1a lane mixing: ContentDigest256
// exposes `lanes` for exactly this kind of binary-ABI consumer and otherwise
// only publishes a hex string.
static std::array<uint8_t, kNnapiCacheTokenBytes> digestTokenBytes(
    const kernelspec::ContentDigest256& digest) {
  std::array<uint8_t, kNnapiCacheTokenBytes> result{};
  for (size_t lane = 0; lane < digest.lanes.size(); ++lane) {
    for (size_t byte = 0; byte < sizeof(uint64_t); ++byte) {
      result[lane * sizeof(uint64_t) + byte] =
          static_cast<uint8_t>((digest.lanes[lane] >> (byte * 8)) & 0xffU);
    }
  }
  return result;
}

static void mixNnapiCacheToken(
    std::array<uint8_t, kNnapiCacheTokenBytes>& token,
    const std::string& loweringIdentity) {
  kernelspec::ContentDigest256 digest;
  digest.mix(token.data(), token.size());
  digest.mixString(loweringIdentity);
  token = digestTokenBytes(digest);
}

static std::string nnapiCacheTokenHex(
    const std::array<uint8_t, kNnapiCacheTokenBytes>& token) {
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (uint8_t value : token) {
    output << std::setw(2) << static_cast<unsigned int>(value);
  }
  return output.str();
}

// The segment's central compilation identity (kernelspec::CompilationIdentity,
// EmissionIdentity.h): the one descriptor walk, shared with the build
// coverage report's NNAPI_IDENTITY golden lines.
static std::string compilationIdentity(const kernelspec::DeviceProfile& device, NativeSlot* slots,
    int startSlot, int endSlot, int totalSlots, NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalInputs, int numExternalInputs) {
  kernelspec::CompilationIdentity identity(startSlot, endSlot);
  for (int slot = startSlot; slot <= endSlot; ++slot) {
    const auto dispatch = kernelspec::dispatchSlot(device, slots, slot, totalSlots, outputSlots,
                                                   totalOutputSlots, externalInputs, numExternalInputs);
    identity.add(kernelspec::compilationSlotDescriptor(dispatch));
  }
  return identity.hex();
}

static LongType compactNnapiCacheKey(const std::string& artifactIdentity) {
  uint64_t hash = 1469598103934665603ULL;
  for (unsigned char value : artifactIdentity) {
    hash ^= static_cast<uint64_t>(value);
    hash *= 1099511628211ULL;
  }
  if (hash == 0) hash = 1;
  return static_cast<LongType>(hash);
}

static std::string makeRequestedOutputIdentity(
    const int* requestedOutputSlotIndices, int numRequestedOutputs) {
  std::vector<int> outputs;
  if (requestedOutputSlotIndices != nullptr && numRequestedOutputs > 0) {
    outputs.assign(requestedOutputSlotIndices,
                   requestedOutputSlotIndices + numRequestedOutputs);
    std::sort(outputs.begin(), outputs.end());
    outputs.erase(std::unique(outputs.begin(), outputs.end()), outputs.end());
  }
  kernelspec::ContentDigest256 digest;
  digest.mixString("nnapi-requested-outputs-v1");
  const int outputCount = static_cast<int>(outputs.size());
  digest.mixValue(outputCount);
  for (int output : outputs) digest.mixValue(output);
  return digest.hex();
}

// The NNAPI-local signed-pointwise INT8 ADD/MUL/LOGISTIC lowering and its
// Q4_K CONV_2D sibling (below) were a compiled-boundary optimization that
// never reached model construction: buildModel always sets
// compiled.backendCacheAbi to kDirectNnapiLoweringAbi, so the boundary-
// transform-tagged execution paths keyed on their ABI strings were
// structurally unreachable, and building a SignedPointwiseLoweringContract
// never changed one bit of the emitted model -- only its (equally unused)
// cache identity. Removed rather than kept as a non-functional classifier:
// the row-level idioms it depended on (binary-primitive-over-tensors,
// sigmoid, reduce-mean, the RMS producer chain) are what
// kernelspec::ProgramIdioms.h and kernelspec::classifyNormalizationLineage
// now answer centrally for every delegation backend that has a real
// consumer for the answer.

static int findProducerSlot(NativeSlot* slots, int endExclusive,
                            int sourceIndex) {
  if (slots == nullptr || sourceIndex < 0) return -1;
  for (int slotIndex = endExclusive - 1; slotIndex >= 0; --slotIndex) {
    const auto& wiring = slots[slotIndex].wiring;
    if (wiring.outputSlotIndices == nullptr) continue;
    for (int outputIndex = 0; outputIndex < wiring.numOutputs; ++outputIndex) {
      if (wiring.outputSlotIndices[outputIndex] == sourceIndex) return slotIndex;
    }
  }
  return -1;
}

// ─── Q4_K vendor binding (selected, not just described) ────────────────────
//
// Tensor G3's calibrated projection uses per-channel INT8 CONV_2D, not an
// elementary CONTRACT over the packed weight bytes. The central KernelSpec
// owns and selects that delegation: kernelspec::describeCalibratedContraction
// (CalibratedContraction.h) recognizes the row (logical batch/M/N/K,
// presentation, the finalized sdx.nnapi.q4.calibration.v1 ABI) and
// kernelspec::convertCalibratedWeights produces the requantized per-channel
// filter/bias through the one shared ggmlDequantize decode. NNAPI owns only
// the CONV_2D ABI mapping (the lane's CALIBRATED_CONTRACT/1 entry in
// nnapiApiMappings); it parses nothing and requantizes nothing itself.
//
// The CONV_2D statement now lives beside the lane's other ABI statements
// (nnapiCalibratedCall, NnapiKernelExprLane.cpp): buildModel's slot loop
// selects the row through nnapiCalibratedAdmission (the central metadata,
// never an op-name classifier or a buildModel pre-pass) and emits the vendor
// binding, binding the converted constants from the artifact-owned
// QuantizedQ4KConstant record so the pointers NNAPI retains stay valid for
// every execution of the compiled model.

static std::array<uint8_t, kNnapiCacheTokenBytes> makeNnapiCacheToken(
    const std::string& modelKey, int startSlot, int endSlot, LongType shapeKey) {
  const std::string material = modelKey + ":" + std::to_string(startSlot) + ":" +
                               std::to_string(endSlot) + ":" +
                               std::to_string(static_cast<long long>(shapeKey));
  std::array<uint8_t, kNnapiCacheTokenBytes> token{};
  for (size_t lane = 0; lane < 4; ++lane) {
    uint64_t hash = 1469598103934665603ULL ^
                    (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(lane + 1));
    for (unsigned char value : material) {
      hash ^= static_cast<uint64_t>(value);
      hash *= 1099511628211ULL;
    }
    for (size_t byte = 0; byte < sizeof(hash); ++byte) {
      token[lane * sizeof(hash) + byte] =
          static_cast<uint8_t>((hash >> (byte * 8)) & 0xffU);
    }
  }
  return token;
}

#if defined(SD_NNAPI_ACCELERATOR_ONLY)
#define SD_NNAPI_STRINGIFY_INNER(value) #value
#define SD_NNAPI_STRINGIFY(value) SD_NNAPI_STRINGIFY_INNER(value)
#if defined(SD_NNAPI_REQUIRED_DEVICE_NAME)
static constexpr const char* kRequiredNnapiAcceleratorDevice =
    SD_NNAPI_STRINGIFY(SD_NNAPI_REQUIRED_DEVICE_NAME);
#else
static constexpr const char* kRequiredNnapiAcceleratorDevice = "google-edgetpu";
#endif
#endif

// ─── Data type support ──────────────────────────────────────────────────────

int32_t NnapiGraphBackend::toNnapiOperandType(DataType dt) {
  // The one ElementKind -> NNAPI OperandCode table (ADR-0154;
  // kernelspec/NnapiElements.h), shared with NnapiKernelExprLane.cpp's
  // dataTypeToNnapiCode instead of each TU keeping its own copy. INT8/UINT8
  // are deliberately not mapped there: this backend has no quantization
  // parameter plumbing (scale/zero-point), and declaring QUANT8 operands
  // with scale = 0 would be an invalid model. Unsupported non-floating
  // types are rejected during model construction instead of silently
  // reinterpreted; operator() returns -1 for them unchanged.
  return kernelspec::nnapiStorageElements()(dt);
}

bool NnapiGraphBackend::isNnapiSupportedType(DataType dt) {
  return toNnapiOperandType(dt) >= 0;
}

// ─── Construction / singleton ───────────────────────────────────────────────

// Every build compiles for exactly one explicitly selected device
// (ANeuralNetworksCompilation_createForDevices) after classifying the model
// against it (ANeuralNetworksModel_getSupportedOperationsForDevices):
// ANeuralNetworksCompilation_create lets Android partition the model or run
// it on its CPU implementation, so a model it accepts proves nothing about
// where it runs. An accelerator-only build requires its named accelerator; any
// other build selects the first ACCELERATOR-type device, else the first
// GPU-type device, in enumeration order, and never a CPU, OTHER or UNKNOWN
// device. Device selection needs API 29, so below it NNAPI is unavailable.
bool NnapiGraphBackend::resolveRequiredAcceleratorDevice() {
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
#if defined(SD_NNAPI_ACCELERATOR_ONLY)
  requiredDeviceName_ = kRequiredNnapiAcceleratorDevice;
#else
  requiredDeviceName_.clear();
#endif
  const auto selectionRank = [this](const char* name, int32_t type) {
    if (!requiredDeviceName_.empty())
      return std::string(name) == requiredDeviceName_ && type == ANEURALNETWORKS_DEVICE_ACCELERATOR ? 1 : 0;
    if (type == ANEURALNETWORKS_DEVICE_ACCELERATOR) return 2;
    if (type == ANEURALNETWORKS_DEVICE_GPU) return 1;
    return 0;
  };
  const char* requirement = requiredDeviceName_.empty() ? "first-accelerator-else-gpu" : requiredDeviceName_.c_str();

  uint32_t deviceCount = 0;
  int result = ANeuralNetworks_getDeviceCount(&deviceCount);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    setNnapiSelectedAcceleratorDevice(nullptr, "");
    DSP_DIAG(BACKEND,
             "NNAPI_DEVICE_SELECTION_FAILED required=%s getDeviceCount=%s (%d)",
             requirement, nnapiStatusName(result), result);
    return false;
  }

  int bestRank = 0;
  for (uint32_t deviceIndex = 0; deviceIndex < deviceCount; ++deviceIndex) {
    ANeuralNetworksDevice* device = nullptr;
    if (ANeuralNetworks_getDevice(deviceIndex, &device) != ANEURALNETWORKS_NO_ERROR ||
        device == nullptr) {
      continue;
    }

    const char* deviceName = nullptr;
    const char* deviceVersion = nullptr;
    int32_t deviceType = ANEURALNETWORKS_DEVICE_UNKNOWN;
    int64_t featureLevel = 0;
    if (ANeuralNetworksDevice_getName(device, &deviceName) != ANEURALNETWORKS_NO_ERROR ||
        deviceName == nullptr ||
        ANeuralNetworksDevice_getType(device, &deviceType) != ANEURALNETWORKS_NO_ERROR ||
        ANeuralNetworksDevice_getFeatureLevel(device, &featureLevel) !=
            ANEURALNETWORKS_NO_ERROR) {
      continue;
    }
    (void)ANeuralNetworksDevice_getVersion(device, &deviceVersion);

    DSP_DIAG(BACKEND,
             "NNAPI_DEVICE_DISCOVERED index=%u name=%s type=%d version=%s feature_level=%lld",
             deviceIndex, deviceName, deviceType,
             deviceVersion != nullptr ? deviceVersion : "unknown",
             static_cast<long long>(featureLevel));

    const int rank = selectionRank(deviceName, deviceType);
    if (rank <= bestRank) continue;

    bestRank = rank;
    requiredDevice_ = device;
    selectedDeviceIndex_ = static_cast<int>(deviceIndex);
    selectedDeviceName_ = deviceName;
    selectedDeviceVersion_ = deviceVersion != nullptr ? deviceVersion : "unknown";
    selectedDeviceType_ = deviceType;
    selectedDeviceFeatureLevel_ = featureLevel;
  }

  if (requiredDevice_ == nullptr) {
    setNnapiSelectedAcceleratorDevice(nullptr, "");
    DSP_DIAG(BACKEND,
             "NNAPI_DEVICE_SELECTION_FAILED required=%s discovered=%u reason=no_eligible_device",
             requirement, deviceCount);
    return false;
  }
  setNnapiSelectedAcceleratorDevice(requiredDevice_, selectedDeviceName_);
  DSP_DIAG(BACKEND,
           "NNAPI_DEVICE_SELECTED required=%s name=%s type=%d version=%s feature_level=%lld",
           requirement, selectedDeviceName_.c_str(), selectedDeviceType_, selectedDeviceVersion_.c_str(),
           static_cast<long long>(selectedDeviceFeatureLevel_));
  populateNnapiDeviceProfile();
  return true;
#else
  setNnapiSelectedAcceleratorDevice(nullptr, "");
  DSP_DIAG(BACKEND,
           "NNAPI_DEVICE_SELECTION_FAILED reason=api_below_29: compilation cannot be pinned to one device");
  return false;
#endif
}

// Builds this backend's kernelspec::DeviceProfile from the device
// resolveRequiredAcceleratorDevice() selected and registers it centrally, the
// same way every other kernelspec lane's device enumeration does. The two
// canonical NNAPI profiles are the Tensor G3 Edge TPU accelerator
// ("nnapi:google-edgetpu", the only device the Q4_K CONV_2D path above
// targets) and a generic NNAPI GPU delegate ("nnapi:gpu").
void NnapiGraphBackend::populateNnapiDeviceProfile() {
  kernelspec::DeviceProfile profile;
  profile.engine = kernelspec::kEngineNnapi;
  // NNAPI exposes exactly one selected accelerator to this process (the
  // device resolveRequiredAcceleratorDevice() picked); registerDeviceProfile
  // throws on a negative ordinal (DeviceProfile.cpp), and an unplaced slot
  // (targetDeviceId -1) resolves through findDeviceProfile to
  // AffinityManager::currentDeviceId() rather than this ordinal, so 0 both
  // satisfies the constructor contract and names this backend's one device.
  profile.ordinal = 0;
  const bool isEdgeTpu = !selectedDeviceName_.empty() &&
                         selectedDeviceName_.find("edgetpu") != std::string::npos;
  profile.deviceId = isEdgeTpu ? "nnapi:google-edgetpu" : "nnapi:gpu";
  profile.acceleratorName = selectedDeviceName_.empty() ? "nnapi" : selectedDeviceName_;
  // The capability facts are the device class's (kernelspec::applyNnapiDeviceFacts,
  // DeviceClassFacts.h), which the canonical NNAPI samples apply too:
  //  - NnapiKernelExprLane's CONTRACT statement (tokenContract ->
  //    ANEURALNETWORKS_BATCH_MATMUL) requires DeviceCapability::MATRIX_UNIT
  //    (nnapiTensorTable()'s lane.require call); F32 x F32 -> F32 is the one
  //    tuple this lane actually implements (see nnapiTensorTable's own
  //    covers()/contracts() comments), so FLOAT32 is the only matrix-unit type;
  //  - BOOL is ANEURALNETWORKS_TENSOR_BOOL8 on every NNAPI device
  //    (nnapiStorageElements), so 8-bit storage holds on every device, not only
  //    on the Edge TPU; NNAPI delegates quantized ops whole, so the lane emits
  //    no packed int8 dot;
  //  - the Edge TPU accelerator is the only device this backend's Q4_K
  //    per-channel-quantized CONV_2D path (buildQ4KConvOperation above) targets.
  kernelspec::applyNnapiDeviceFacts(profile, isEdgeTpu);
  // A versioned vendor ABI is available only when the selected device
  // enumerates that feature level; table registration alone proves nothing.
  static_assert(kernelspec::kNnapiFeatureLevel6 == ANEURALNETWORKS_FEATURE_LEVEL_6,
                "VendorDeviceApis.h's feature level 6 must equal the SDK's enumerator");
  profile.apis = kernelspec::nnapiDeviceApis(selectedDeviceFeatureLevel_);
  nnapiDeviceProfile_ = profile;
  kernelspec::registerDeviceProfile(kernelspec::kEngineNnapi, profile);
}

void NnapiGraphBackend::CompiledModel::publish(kernelspec::CentralLaneEvidenceStage stage) {
  using Stage = kernelspec::CentralLaneEvidenceStage;
  if (evidenceIdentity.empty()) THROW_EXCEPTION("NNAPI evidence requires a real nonempty model identity");
  auto& once = stage == Stage::GENERATED ? generatedEvidence : stage == Stage::COMPILED ? compiledEvidence :
               stage == Stage::EXECUTED ? executedEvidence : reusedEvidence;
  std::call_once(once, [&]() {
    for (const auto& member : centralMembers)
      kernelspec::recordCentralLaneEvidence(kernelspec::kEngineNnapi, member.dispatch, stage, evidenceIdentity);
  });
}

bool NnapiGraphBackend::CompiledModel::matchesArguments(const NativeSlot* slots) const {
  if (slots == nullptr) return false;
  const auto same = [](const auto& expected, const auto* actual, int count) {
    return count >= 0 && expected.size() == static_cast<size_t>(count) &&
        (count == 0 || (actual != nullptr && std::memcmp(expected.data(), actual, expected.size() * sizeof(*actual)) == 0));
  };
  for (const auto& member : centralMembers) {
    const auto& live = slots[member.slotIndex];
    const auto& descriptor = member.compilationDescriptor;
    const auto& args = live.args;
    if (live.ident.opHash != descriptor.opHash || live.legacy.legacyOpType != descriptor.legacyFamily ||
        live.legacy.legacyOpNum != descriptor.legacyOpNum ||
        // A BOUND_WORDS bound (ADR-0194) is its ordinal in the descriptor: compare through the same rule.
        (!same(descriptor.tArgs, args.tArgs, args.numTArgs) &&
         kernelspec::compilationTArgs(member.dispatch, args.runtimeTArgs()) != descriptor.tArgs) ||
        !same(descriptor.bArgs, args.bArgs, args.numBArgs) || !same(descriptor.dArgs, args.dArgs, args.numDArgs) ||
        args.numSArgs < 0 || static_cast<size_t>(args.numSArgs) != descriptor.sArgs.size() ||
        (args.numSArgs != 0 && args.sArgs == nullptr)) return false;
    for (size_t s = 0; s < descriptor.sArgs.size(); ++s)
      if (descriptor.sArgs[s] != args.sArgs[s]) return false;
    if (!same(descriptor.iArgs, args.iArgs, args.numIArgs)) {
      const auto live = args.runtimeIArgs();
      if (!kernelspec::runtimeStateBindingRejection(member.dispatch, live, args.runtimeTArgs()).empty() ||
          kernelspec::compilationIArgs(member.dispatch, live) != descriptor.iArgs) return false;
    }
  }
  return true;
}

NnapiGraphBackend::NnapiGraphBackend() {
  apiLevel_ = getAndroidApiLevel();
  nnapiAvailable_ = (apiLevel_ >= 27);
  if (nnapiAvailable_ && !resolveRequiredAcceleratorDevice()) {
    nnapiAvailable_ = false;
  }
  if (nnapiAvailable_) {
    DSP_DIAG(BACKEND, "NnapiGraphBackend: NNAPI available (API level %d)", apiLevel_);
  } else {
    DSP_DIAG(BACKEND,
             "NnapiGraphBackend: NNAPI unavailable or required accelerator missing (API level %d)",
             apiLevel_);
  }
}

NnapiGraphBackend::~NnapiGraphBackend() {
  invalidateCache();
}

NnapiGraphBackend& NnapiGraphBackend::getInstance() {
  static NnapiGraphBackend* instance = nullptr;
  static std::once_flag initFlag;
  std::call_once(initFlag, []() {
    instance = new NnapiGraphBackend();
  });
  return *instance;
}

bool NnapiGraphBackend::isAvailable() const {
  return nnapiAvailable_;
}

bool NnapiGraphBackend::isResolvable(
    const GraphBackendRequest& request) const {
  return request.executionMode == GraphExecutionMode::GEM_NNAPI ||
         request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID ||
         request.executionMode == GraphExecutionMode::GEM_AUTO ||
         request.executionMode == GraphExecutionMode::GEM_PORTABLE_REPLAY;
}

int NnapiGraphBackend::resolutionPriority(
    const GraphBackendRequest& request) const {
  if (request.executionMode == GraphExecutionMode::GEM_NNAPI ||
      request.executionMode == GraphExecutionMode::GEM_ARM_HYBRID) {
    return 1000;
  }
  return 300;
}

GraphBackendPlanningPolicy NnapiGraphBackend::planningPolicy(
    const GraphBackendRequest& request) const {
  GraphBackendPlanningPolicy policy;
  policy.artifactKind = GraphBackendArtifactKind::DIRECT_COMPILED;
  policy.materializesAllFrameworkSlots = false;
  policy.requiresShapePrePass = true;
  policy.requiresSuccessfulShapePrePass = true;
  // Q4_K scales are immutable per-op deployment metadata. Shape inference is
  // sufficient preparation; the first value-producing execution must use the
  // finalized device artifact rather than becoming a calibration sample.
  policy.precompileBeforeFirstExecution = true;
  policy.allowsShapeOnlyWarmup = true;
  policy.deferCompilationUntilPlanFreeze = false;
  policy.requiresPrecommitFunctionalWarmup = false;
  policy.requiresCapabilityPartitioning = true;
  policy.requiresCompleteLowering =
      request.executionMode == GraphExecutionMode::GEM_NNAPI;
  policy.preferredMaxSegmentOps = kMaxNnapiSegmentOps;
  policy.separateMatrixMultiplySegments = true;
  return policy;
}

GraphBackendCompilationReadiness NnapiGraphBackend::compilationReadiness(
    const GraphBackendRequest& request, NativeSlot* slots, int start,
    int end) const {
  (void)request;
  if (slots == nullptr || start < 0 || end < start) {
    return GraphBackendCompilationReadiness::blocked(
        "invalid slot range for NNAPI compilation readiness");
  }
  return {};
}

// ─── Segment analysis ───────────────────────────────────────────────────────
//
// canResolveSlot, slotRejection AND slotDeviceProfile are answered by
// GraphBackend's own defaults now that kernelLaneEngine() is non-null: they
// route through laneSlotRejection (kernelspec/RowDispatch.h) to the central
// dispatcher, and slotDeviceProfile's own default resolves from
// kernelspec::findDeviceProfile(engine, slot.targetDeviceId, profile) against
// whatever this backend registered at device enumeration
// (populateNnapiDeviceProfile, resolveRequiredAcceleratorDevice). NNAPI never
// classifies a row's category or looks up a vendor op code itself, and carries
// no bounded-segment-size admission rule of its own. A calibrated quantized
// contraction is no exception: kernelspec::resolveProgramMapping resolves its
// CALIBRATED_CONTRACT/1 region against this lane's registered mappings, so the
// central answer already admits it. A range is admitted centrally as well: the
// lane does not declare LaneTableTraits::retypesStorageViewsInRange, because
// NNAPI has no bit-reinterpret operation and a model operand carries one type,
// so admitDispatchRange refuses a range that holds one value at two storage
// types (ADR-0141 "A storage-view operand") and the planner cuts the segment
// before the reader.

const char* NnapiGraphBackend::kernelLaneEngine() const {
  return kernelspec::kEngineNnapi;
}

// ─── Operand helpers ────────────────────────────────────────────────────────

bool NnapiGraphBackend::addOperand(ANeuralNetworksModel* model, NDArray* arr,
                                    uint32_t& nextOperand,
                                    uint32_t* outIdx) {
  if (arr == nullptr || outIdx == nullptr) return false;
  uint32_t idx = nextOperand++;

  // Metadata-only operand declaration: NNAPI only reads dtype and shape here,
  // never the backing buffer (executeSegment stages non-contiguous live inputs).
  // Avoiding arr->dup('c') keeps shape-only precompile safe on storageless
  // metadata-only placeholders.
  auto dt = arr->dataType();
  int32_t nnapiType = toNnapiOperandType(dt);
  if (nnapiType < 0) {
    if (!kernelspec::elementTypeInfo(dt).isFloat()) {
      // INT64 and other non-floating types have no NNAPI representation. A
      // silent conversion to FLOAT32 would change integer semantics (exact
      // only below 2^24) — reject the operand so the whole segment falls
      // back instead.
      DSP_DIAG(COMPILE,
               "NnapiGraphBackend: unsupported non-floating operand type %d "
               "cannot be represented in NNAPI",
               static_cast<int>(dt));
      return false;
    }
    // Unsupported floating type (DOUBLE, BFLOAT16, ...): NNAPI has no tensor
    // representation for it. Casting to FLOAT32 here would silently run
    // this operand's compute at FLOAT32 precision while the graph believes
    // it got the declared dtype's true precision -- that is a real
    // correctness bug, not a compatibility shim. Reject the
    // operand so the caller supplies the whole slot/segment to the native
    // backend instead, which executes at the real dtype's true precision
    // (ADR-0141 "supply").
    DSP_DIAG(BACKEND,
             "NnapiGraphBackend: supplied operand to native -- floating "
             "dtype %d has no NNAPI tensor representation; a FLOAT32 "
             "rebind would silently change compute precision",
             static_cast<int>(dt));
    return false;
  }

  auto shape = arr->shapeOf();
  int rank = arr->rankOf();

  // Scalars: NNAPI doesn't support rank-0 tensors, represent as rank-1 with dim=1
  std::vector<uint32_t> dims;
  if (rank == 0) {
    dims.push_back(1);
  } else {
    dims.resize(rank);
    for (int d = 0; d < rank; d++) {
      dims[d] = static_cast<uint32_t>(shape[d]);
    }
  }

  ANeuralNetworksOperandType operandType;
  operandType.type = nnapiType;
  operandType.dimensionCount = static_cast<uint32_t>(dims.size());
  operandType.dimensions = dims.data();
  operandType.scale = 0.0f;
  operandType.zeroPoint = 0;

  const int result = ANeuralNetworksModel_addOperand(model, &operandType);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: addOperand failed: %s (%d)",
             nnapiStatusName(result), result);
    return false;
  }
  *outIdx = idx;
  return true;
}

// addScalarOperand/addBoolOperand/addIntVectorOperand/addShapeOperand (the
// per-opcode parameter injectors an older, non-lane buildModel used) are
// gone: they had zero remaining call sites. Every slot now lowers through
// emitNnapiKernelDispatch (NnapiKernelExprLane.cpp): this lane's own
// ExprOp/TensorOp translation tables (nnapiExprTable/nnapiTensorTable) carry
// each statement's full operand set, including padding/stride/axis/
// activation-code parameters (their own addInt32Scalar/addBoolScalar/
// addInt32Constant, built on NnapiKernelExprContext rather than this class),
// so no separate per-opcode parameter injector runs between a slot's
// KernelSpec row and the operation this file adds to the model.

// ─── Model building ─────────────────────────────────────────────────────────

bool NnapiGraphBackend::buildModel(ANeuralNetworksModel* model, CompiledModel& compiled,
                                    NativeSlot* slots, int startSlot, int endSlot,
                                    NDArray** externalInputs, int numExternalInputs,
                                    NDArray** outputSlots, int totalOutputSlots,
                                    int totalSlots,
                                    const int* requestedOutputSlotIndices,
                                    int numRequestedOutputs,
                                    std::vector<int>& operationSourceSlots,
                                    std::vector<ANeuralNetworksOperationType>* operationTypes,
                                    std::string* failureReason,
                                    int* failureSlot) {
  auto failBuild = [&](int slotIdx, const std::string& msg) -> bool {
    if (failureReason != nullptr) *failureReason = msg;
    if (failureSlot != nullptr) *failureSlot = slotIdx;
    return false;
  };
  uint32_t nextOperand = 0;
  operationSourceSlots.clear();
  if (operationTypes != nullptr) operationTypes->clear();
  std::unordered_set<uint32_t> operationOutputOperands;
  kernelspec::ContentDigest256 programDigest;
  programDigest.mixString(nnapiDeviceProfile_.profileKey());

  // setOperandValue can retain large constants through compilation. Storage
  // belongs to the artifact, not this model-construction stack frame.
  auto& vectorStorage = compiled.int32Constants;
  // Calibrated Q4_K records reserve BEFORE the first emission: NNAPI retains
  // the bound constant pointers, so a later reallocation would move an earlier
  // record's bytes out from under a compiled model. One record per slot at
  // most, and a bounded segment is at most kMaxNnapiSegmentOps slots.
  compiled.q4kConstants.reserve(static_cast<size_t>(endSlot - startSlot + 1));

  // Persistent storage for NnapiKernelExprLane literal operands (ADR-0141
  // M1-M4): every ExprOp/token statement that adds a constant writes through
  // these, the same lifetime vectorStorage already gives buildModel's own
  // literal operands.
  auto& laneInt32Pool = compiled.int32Constants;
  auto& laneFloatPool = compiled.floatConstants;
  auto& laneBoolPool = compiled.boolConstants;

  // Track which source indices map to which NNAPI operands
  std::unordered_map<int, uint32_t> sourceToOperand;

  // Device-exact vendor-primitive lowering (Q4_K's quantized CONV_2D,
  // signed-pointwise INT8 ADD/MUL/LOGISTIC) is a RowDispatch CONTRACT /
  // type-binding concern, not a buildModel pre-pass: this lane builds only
  // from the per-slot translation below.
  //
  // The calibrated Q4_K row is the one CONTRACT/type-binding row whose vendor
  // selection the central KernelSpec publishes directly: buildModel's slot
  // loop asks the lane's central CALIBRATED_CONTRACT/1 selection (the same
  // metadata the dispatcher and admission read) before the ordinary tables.
  // A segment holding a labelled row therefore emits the per-channel INT8
  // CONV_2D on exactly that row and keeps backendCacheAbi on the calibrated
  // ABI so the boundary/cache identity names the ABI that actually ran.
  compiled.backendCacheAbi = kDirectNnapiLoweringAbi;

  // Identify all outputs produced within this segment
  std::unordered_set<int> segmentOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      segmentOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  // Use the same backend-neutral dataflow contract as other graph backends.
  // NNAPI-specific operand construction begins only after visibility is resolved.
  const auto externalOutputSet = computeExternallyVisibleOutputSlots(
      slots, startSlot, endSlot, totalSlots, externalInputs, numExternalInputs, outputSlots, totalOutputSlots,
      requestedOutputSlotIndices, numRequestedOutputs);

  // Range-level admission (the planner's own predicate, by engine name) on
  // exactly the live range about to be built, right before any operand
  // construction begins. The per-slot translation below re-admits each
  // member on its own (central dispatch/admission), but never asked whether
  // the whole range's combined output working set admits as one range the
  // way laneSegmentAdmission (RowDispatchBackend.cpp) does for a plan-time
  // segment -- this eager, device-cache-aware builder has no plan-time
  // shape cache to run that full planner admission against, so it gates on
  // the same engine-keyed admitRangeOnRegisteredLane predicate instead,
  // additively, without reusing its RowDispatch descriptions below (no
  // members-reuse refactor of this function).
  {
    std::vector<kernelspec::RowDispatch> rangeMembers;
    rangeMembers.reserve(static_cast<size_t>(endSlot - startSlot + 1));
    for (int i = startSlot; i <= endSlot; ++i)
      rangeMembers.push_back(kernelspec::dispatchSlot(nnapiDeviceProfile_, slots, i, totalSlots, outputSlots,
                                                       totalOutputSlots, externalInputs, numExternalInputs));
    const std::vector<LongType> published(externalOutputSet.begin(), externalOutputSet.end());
    const std::string rangeRejection =
        kernelspec::admitRangeOnRegisteredLane(kernelspec::kEngineNnapi, rangeMembers, published).text();
    if (!rangeRejection.empty()) {
      DSP_DIAG(COMPILE, "NnapiGraphBackend: range [%d-%d] admission rejected: %s", startSlot, endSlot,
               rangeRejection.c_str());
      return failBuild(startSlot, "buildModel range admission rejected: " + rangeRejection);
    }
    // That admission also refuses a range holding one value at two storage types
    // (admitDispatchRange's storageRetypeEdgeRejection: this lane does not
    // declare LaneTableTraits::retypesStorageViewsInRange), so an eager build that
    // did not come through planning is refused with the same reason as a planned
    // range is cut.
  }

  // Resolve a wiring source index to its NDArray (external input or output
  // slot). Shared by operand construction and shape-contract validation.
  // planSourceArray (GraphBackendCommon.h) is the one bounds-checked
  // resolution every backend reads this exact branch through now (ADR-0159
  // B7) -- this used to be its own locally-named copy of the same logic.
  auto resolveSourceArray = [&](int srcIdx) -> NDArray* {
    return planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
  };

  // NNAPI's tensor type set is FLOAT32/HALF/INT32/BOOL only (isNnapiSupportedType),
  // the same four types nnapiTensorTable()'s holdsInputs/holdsOutputs now declares
  // (NnapiKernelExprLane.cpp, ADR-0141 "operand storage is a lane-table declaration")
  // for central admission (operandStorageRejection, consulted by admitDispatch
  // before any slot in [startSlot, endSlot] is routed to this backend) to read.
  // A real dtype outside that set (DOUBLE, BFLOAT16) has no admissible NNAPI
  // operand representation. Rebinding it to FLOAT32 here would silently run
  // this slot's compute at FLOAT32 precision and hand the result back as if
  // it were the declared dtype's true value -- a correctness bug, not a
  // compatibility shim. There is no FLOAT32 fallback:
  // every call site below must treat DataType::UNKNOWN as a hard admission
  // failure for the slot/segment, which forces a segment boundary and lets
  // the slot execute on the native backend at its real precision (ADR-0141
  // "supply"). Kept as a defense-in-depth runtime check rather than removed
  // outright: unlike the input path below (which `addOperand`'s own
  // non-floating/non-real rejection also catches), an *output* array's real
  // dtype reaching this function has no other local gate, so this is not a
  // pure duplicate of the now-central holdsInputs/holdsOutputs fact -- it is
  // the one place that fact is re-verified against the actual bound array.
  auto bindingDataType = [&](DataType sourceType) -> DataType {
    return isNnapiSupportedType(sourceType) ? sourceType : DataType::UNKNOWN;
  };

  // Declines (and BACKEND-diagnoses) a slot whose input/output array dtype
  // has no NNAPI tensor representation, instead of letting the caller build
  // an operand at a silently reduced precision. Returns true iff the caller
  // must abort construction of this slot/segment and let it execute on the
  // native backend (ADR-0141 "supply"). Non-real unsupported types (e.g.
  // INT64) are intentionally not handled here -- those already fail via
  // addOperand's own non-floating rejection, which changes no float
  // precision. For an *input* array this duplicates addOperand's own
  // real-dtype rejection (kept for the earlier, BACKEND-categorized
  // diagnostic); for an *output* array -- never passed through addOperand --
  // this is the only runtime check against the dtype set nnapiTensorTable()'s
  // holdsInputs/holdsOutputs now declares centrally, so it stays a decline
  // rather than becoming an unconditional THROW: a mismatch here is only
  // provably an admission defect for inputs, not for every output path this
  // function is reached from.
  auto declineUnsupportedRealType = [&](DataType type, int slotIdx, const char* what,
                                         int ordinal) -> bool {
    if (isNnapiSupportedType(type) || !kernelspec::elementTypeInfo(type).isFloat()) return false;
    DSP_DIAG(BACKEND,
             "NNAPI admission declines slot %d (%s) to native: %s %d dtype %d "
             "has no NNAPI tensor representation; a FLOAT32 rebind would "
             "silently change compute precision",
             slotIdx, slots[slotIdx].ident.opName.c_str(), what, ordinal,
             static_cast<int>(type));
    return true;
  };

  auto addRawOperandDescriptor = [&](int32_t nnapiType,
                                     const std::vector<LongType>& dimensions,
                                     float scale, int32_t zeroPoint,
                                     uint32_t* outIdx) -> bool {
    if (nnapiType < 0 || dimensions.empty() || outIdx == nullptr ||
        !std::isfinite(scale) || scale < 0.0f) {
      return false;
    }
    std::vector<uint32_t> nnapiDimensions(dimensions.size());
    for (size_t dimension = 0; dimension < dimensions.size(); ++dimension) {
      const LongType value = dimensions[dimension];
      if (value <= 0 ||
          static_cast<unsigned long long>(value) >
              static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
        return false;
      }
      nnapiDimensions[dimension] = static_cast<uint32_t>(value);
    }
    ANeuralNetworksOperandType operandType;
    operandType.type = nnapiType;
    operandType.dimensionCount = static_cast<uint32_t>(nnapiDimensions.size());
    operandType.dimensions = nnapiDimensions.data();
    operandType.scale = scale;
    operandType.zeroPoint = zeroPoint;
    const uint32_t operand = nextOperand++;
    const int result = ANeuralNetworksModel_addOperand(model, &operandType);
    if (result != ANEURALNETWORKS_NO_ERROR) return false;
    *outIdx = operand;
    return true;
  };

  auto addOperandDescriptor = [&](DataType dataType,
                                  const std::vector<LongType>& dimensions,
                                  uint32_t* outIdx) -> bool {
    return addRawOperandDescriptor(toNnapiOperandType(dataType), dimensions,
                                   0.0f, 0, outIdx);
  };

  // An index read's ids bind as TENSOR_INT32 (EMBEDDING_LOOKUP's lookups,
  // NnapiKernelExprLane's tokenTake): the lane's index region is INT32-only
  // (withIndexRegionTypes({INT32})), so an index read over INT64 ids declines
  // at admission and its id array never reaches this builder -- the old
  // saturating INT64_TO_INT32 boundary was provably dead and has been
  // removed. Its axis tensor is a host control (kernelspec::indexReadShapeAxis)
  // and binds no operand.
  std::unordered_set<int> indexReadIdSources;
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    const int idInput = kernelspec::indexReadIdInput(slots[slotIndex]);
    if (idInput >= 0) indexReadIdSources.insert(slots[slotIndex].wiring.inputSourceIndices[idInput]);
  }

  // Decode controls once through the shared contract. Shape controls are not
  // runtime model inputs (INT64 shapes, in particular, need no NNAPI cast).
  std::unordered_map<int, kernelspec::LayoutContract> layoutContracts;
  // Storage-view operands (ADR-0141 "A storage-view operand"): an equal-width
  // bitcast reads its input array's bytes as the signed integer of that width.
  // A model operand is typed once per source, so a source any slot reads as a
  // view is declared here with the view type, and executeSegment binds its live
  // array's bytes as those bits -- never a numeric cast.
  // viewedSourceType: source -> view type, for the model inputs (Phase 1).
  // viewedOperandSources: every source (model input or in-segment result) whose
  // operand is such a view.
  // A source is read at ONE type in every range this builder is given:
  // central range admission (storageRetypeEdgeRejection) does not admit a range that holds a
  // value at one type and reads it at another, so the planner has cut the
  // segment at that edge and the value arrives here as a boundary input or leaves
  // as a boundary output, each bound at its own operand's type. The consumer
  // check in Phase 2 therefore asserts an invariant of admission; it never
  // decides a retype.
  std::unordered_map<int, DataType> viewedSourceType;
  std::unordered_set<int> viewedOperandSources;
  std::unordered_map<int, int> calibratedPackedWeightInput;
  for (int slot = startSlot; slot <= endSlot; ++slot) {
    kernelspec::RowDispatch dispatch = kernelspec::dispatchSlot(
        nnapiDeviceProfile_, slots, slot, totalSlots, outputSlots, totalOutputSlots, externalInputs,
        numExternalInputs);
    if (nnapiCalibratedAdmission(dispatch).empty()) {
      const kernelspec::CalibratedContractionContract calibrated =
          kernelspec::describeCalibratedContraction(dispatch);
      if (calibrated.supported()) {
        calibratedPackedWeightInput[slot] = calibrated.packedWeightInput;
      }
    }
    for (int input = 0;
         input < slots[slot].wiring.numInputs && static_cast<size_t>(input) < dispatch.slot.inputs.size(); ++input) {
      const kernelspec::SlotOperand& operand = dispatch.slot.inputs[static_cast<size_t>(input)];
      if (operand.liveType != DataType::UNKNOWN)
        viewedSourceType[slots[slot].wiring.inputSourceIndices[input]] = operand.type;
    }
    if (dispatch.layout.expansion == kernelspec::LayoutExpansion::NONE) continue;
    if (!dispatch.layout.supported()) { THROW_EXCEPTION(dispatch.layout.reason.c_str()); return false; }
    layoutContracts.emplace(slot, std::move(dispatch.layout));
  }

  // Phase 1: Add input operands (external inputs + pre-segment intermediates)
  for (int i = startSlot; i <= endSlot; i++) {
    const auto calibratedWeightIt = calibratedPackedWeightInput.find(i);
    const int packedWeightInput =
        calibratedWeightIt != calibratedPackedWeightInput.end() ? calibratedWeightIt->second : -1;
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (inp == kernelspec::indexReadAxisInput(slots[i])) continue;
      if (inp == packedWeightInput) continue;
      const auto layout = layoutContracts.find(i);
      if (layout != layoutContracts.end() &&
          std::find(layout->second.dataSrcs.begin(), layout->second.dataSrcs.end(), srcIdx) == layout->second.dataSrcs.end())
        continue;
      if (sourceToOperand.count(srcIdx)) continue;

      bool isExternal = (srcIdx < 0);
      bool isPreSegment = (!isExternal && !segmentOutputs.count(srcIdx));

      if (isExternal || isPreSegment) {
        NDArray* arr = resolveSourceArray(srcIdx);
        if (!arr) {
          DSP_DIAG(COMPILE, "NnapiGraphBackend: null input array for source %d at slot %d", srcIdx, i);
          return failBuild(i, "buildModel null input array for source " + std::to_string(srcIdx));
        }

        const bool indexReadIds = indexReadIdSources.count(srcIdx) != 0 &&
                                  arr->dataType() == DataType::INT32;
        // A source some slot reads as a storage view is typed as that view
        // (its kernel operand type), not as its live array's dtype: the live
        // bytes bind as those bits at execution. An index read's ids keep
        // their own INT32 binding; an INT64 id array is not an index-read
        // binding here -- the admitted lane never plans one, so it takes the
        // ordinary path below and addOperand's non-floating rejection (or the
        // view binding) answers it.
        const auto viewIt = indexReadIds ? viewedSourceType.end() : viewedSourceType.find(srcIdx);
        const bool storageView = viewIt != viewedSourceType.end();
        // ADR-0141 2026-11-27 "NNAPI BFLOAT16 operands": NNAPI has no bfloat16
        // operand type, so a BFLOAT16 input binds as its bytes, a
        // TENSOR_QUANT8_ASYMM_SIGNED [elements, 2] operand (kNnapiBf16Bytes*,
        // NnapiKernelExprLane.h) the lane reads as its exact FLOAT32 widen. The
        // mapping keeps BFLOAT16 as its live and bound dtype, so executeSegment
        // binds the array's own 2 * elements bytes and never casts them.
        const bool bf16Bytes = !indexReadIds && !storageView && arr->dataType() == DataType::BFLOAT16;
        if (!indexReadIds && !storageView && !bf16Bytes &&
            declineUnsupportedRealType(arr->dataType(), i, "input", srcIdx)) {
          return failBuild(i, "buildModel unsupported real input dtype " +
                                  DataTypeUtils::asString(arr->dataType()) +
                                  " for source " + std::to_string(srcIdx));
        }
        // A view type NNAPI has no tensor for yields UNKNOWN, which the
        // operand declaration below rejects: the segment declines.
        const DataType compiledDataType =
            indexReadIds ? DataType::INT32
            : bf16Bytes  ? DataType::BFLOAT16
                         : bindingDataType(storageView ? viewIt->second : arr->dataType());
        uint32_t opIdx = 0;
        std::vector<LongType> dimensions(static_cast<size_t>(arr->rankOf()));
        for (int dimension = 0; dimension < arr->rankOf(); dimension++) {
          dimensions[static_cast<size_t>(dimension)] = arr->sizeAt(dimension);
        }
        // A rank-0 id is declared as [1], as addOperand declares every scalar.
        const bool operandAdded =
            bf16Bytes ? arr->lengthOf() > 0 &&
                            addRawOperandDescriptor(kNnapiBf16BytesCode, {arr->lengthOf(), 2}, kNnapiBf16BytesScale,
                                                    kNnapiBf16BytesZeroPoint, &opIdx)
            : (indexReadIds || storageView)
                ? addOperandDescriptor(compiledDataType, dimensions.empty() ? std::vector<LongType>{1} : dimensions,
                                       &opIdx)
                : addOperand(model, arr, nextOperand, &opIdx);
        if (!operandAdded) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: unsupported input operand type for "
                   "source %d at slot %d",
                   srcIdx, i);
          return failBuild(i, "buildModel addOperand failed for source " + std::to_string(srcIdx) +
                                  " dtype=" + DataTypeUtils::asString(arr->dataType()));
        }
        sourceToOperand[srcIdx] = opIdx;
        if (storageView) viewedOperandSources.insert(srcIdx);
        compiled.inputMappings.push_back(
            {srcIdx, opIdx, false, arr->dataType(), compiledDataType,
             std::move(dimensions),
             arr->dataType() == DataType::INT64 &&
                     compiledDataType == DataType::INT32
                 ? CompiledModel::BoundaryTransform::INT64_TO_INT32
                 : CompiledModel::BoundaryTransform::NONE,
             0.0f, 0});
      }
    }
  }

  // Phase 2: Process each slot. Every slot lowers through the lane's own
  // ExprOp/TensorOp translation tables (nnapiExprTable/nnapiTensorTable) via
  // emitNnapiKernelDispatch: there is no per-op NNAPI opcode table and no
  // per-category builder here. A slot whose KernelSpec row the tables do not
  // translate is rejected here, and the DSP plan layer keeps it off this lane.
  // The model's one BFLOAT16 -> FLOAT32 table, declared by the first BFLOAT16
  // input any slot reads (nnapiBf16Widen).
  uint32_t bf16WidenTable = std::numeric_limits<uint32_t>::max();
  for (int i = startSlot; i <= endSlot; i++) {
    NnapiKernelExprContext ctx;
    ctx.model = model;
    ctx.bf16WidenTable = &bf16WidenTable;
    ctx.nextOperand = &nextOperand;
    ctx.int32Pool = &laneInt32Pool;
    ctx.floatPool = &laneFloatPool;
    ctx.boolPool = &laneBoolPool;
    ctx.operationSourceSlots = &operationSourceSlots;
    ctx.operationTypes = operationTypes;
    ctx.operationOutputOperands = &operationOutputOperands;
    ctx.sourceSlot = i;

    // The slot's tensor inputs, each already added to the model. An index
    // read's axis tensor is a value the plan decodes (shapeAxis below) and
    // carries no operand, and its ids are bound as INT32 (Phase 1).
    std::vector<NnapiKernelExprValue> laneInputs;
    bool laneInputsOk = true;
    const int axisInput = kernelspec::indexReadAxisInput(slots[i]);
    const int idInput = kernelspec::indexReadIdInput(slots[i]);
    const auto calibratedWeightIt = calibratedPackedWeightInput.find(i);
    const int packedWeightInput =
        calibratedWeightIt != calibratedPackedWeightInput.end() ? calibratedWeightIt->second : -1;
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      const int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      NDArray* arr = resolveSourceArray(srcIdx);
      std::vector<LongType> shape =
          arr ? std::vector<LongType>(arr->shapeOf(), arr->shapeOf() + arr->rankOf()) : std::vector<LongType>{};
      if (arr && (inp == axisInput || inp == packedWeightInput)) {
        NnapiKernelExprValue control{0, arr->dataType(), std::move(shape)};
        control.bound = false;
        laneInputs.push_back(std::move(control));
        continue;
      }
      auto operandIt = sourceToOperand.find(srcIdx);
      if (!arr || operandIt == sourceToOperand.end()) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: missing lane input %d for slot %d (%s)",
                 inp, i, slots[i].ident.opName.c_str());
        laneInputsOk = false;
        break;
      }
      const bool idsAsInt32 = inp == idInput && indexReadIdSources.count(srcIdx) != 0 &&
                              arr->dataType() == DataType::INT32;
      laneInputs.push_back({operandIt->second, idsAsInt32 ? DataType::INT32 : arr->dataType(), std::move(shape)});
    }
    if (!laneInputsOk) return failBuild(i, "buildModel missing lane input for slot " + std::to_string(i));

    // Device-exact vendor-primitive selection precedes the ordinary lane
    // translation and comes from the central KernelSpec only: a row the
    // central calibrated-contraction describer recognizes (finalized
    // sdx.nnapi.q4.calibration.v1 calibration over an immutable packed GGML
    // weight) delegates through the lane's registered CALIBRATED_CONTRACT/1
    // CONV_2D mapping (nnapiApiMappings), never through an op-name classifier
    // or a buildModel pre-pass. A labelled row whose emission fails is a
    // named decline of the whole segment -- it never silently lowers to the
    // ordinary f32 BATCH_MATMUL path.
    {
      const kernelspec::RowDispatch slotDispatch = kernelspec::dispatchSlot(
          nnapiDeviceProfile_, slots, i, totalSlots, outputSlots, totalOutputSlots, externalInputs,
          numExternalInputs);
      std::string calibratedReason = nnapiCalibratedAdmission(slotDispatch);
      if (calibratedReason.empty()) {
        const kernelspec::RowDispatch& calibratedDispatch = slotDispatch;
        NDArray* packedWeights = nullptr;
        for (int inp = 0; inp < slots[i].wiring.numInputs && packedWeights == nullptr; ++inp) {
          const int srcIdx = slots[i].wiring.inputSourceIndices[inp];
          NDArray* candidate = resolveSourceArray(srcIdx);
          if (candidate != nullptr && (candidate->dataType() == DataType::INT8 ||
                                       candidate->dataType() == DataType::UINT8))
            packedWeights = candidate;
        }
        // The activation operand is the row's first presented input that the
        // central contract binds as its left operand; the resolved call's
        // inputs[0] names that central ordinal and the packed weight is the
        // right one, already found above.
        if (laneInputs.empty() || !laneInputs.front().bound) {
          DSP_DIAG(COMPILE,
                   "NNAPI_CALIBRATED_EMIT_DECLINED seg[%d-%d] slot=%d reason=missing_activation_operand",
                   startSlot, endSlot, i);
          return false;
        }
        if (packedWeights == nullptr) {
          DSP_DIAG(COMPILE,
                   "NNAPI_CALIBRATED_EMIT_DECLINED seg[%d-%d] slot=%d reason=missing_packed_weight_operand",
                   startSlot, endSlot, i);
          return false;
        }
        NnapiKernelExprContext calibratedCtx;
        calibratedCtx.model = model;
        calibratedCtx.nextOperand = &nextOperand;
        calibratedCtx.int32Pool = &laneInt32Pool;
        calibratedCtx.floatPool = &laneFloatPool;
        calibratedCtx.boolPool = &laneBoolPool;
        calibratedCtx.operationSourceSlots = &operationSourceSlots;
        calibratedCtx.operationTypes = operationTypes;
        calibratedCtx.operationOutputOperands = &operationOutputOperands;
        calibratedCtx.sourceSlot = i;
        calibratedCtx.q4kConstants = &compiled.q4kConstants;
        calibratedCtx.bf16WidenTable = &bf16WidenTable;
        std::vector<uint32_t> calibratedOutputs;
        if (!nnapiCalibratedCall(calibratedDispatch, packedWeights, laneInputs.front().operand,
                                 calibratedCtx, calibratedReason, calibratedOutputs)) {
          DSP_DIAG(COMPILE,
                   "NNAPI_CALIBRATED_EMIT_DECLINED seg[%d-%d] slot=%d reason=%s",
                   startSlot, endSlot, i, calibratedReason.c_str());
          return failBuild(i, "buildModel calibrated Q4_K emit failed: " + calibratedReason);
        }
        if (calibratedOutputs.size() != static_cast<size_t>(slots[i].wiring.numOutputs)) {
          DSP_DIAG(COMPILE,
                   "NNAPI_CALIBRATED_EMIT_DECLINED seg[%d-%d] slot=%d "
                   "reason=calibrated_operand_count_mismatch produced=%zu declared=%d",
                   startSlot, endSlot, i, calibratedOutputs.size(), slots[i].wiring.numOutputs);
          return false;
        }
        for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
          const int outIdx = slots[i].wiring.outputSlotIndices[o];
          sourceToOperand[outIdx] = calibratedOutputs[static_cast<size_t>(o)];
          if (externalOutputSet.count(outIdx)) {
            NDArray* arr = outputSlots[outIdx];
            if (declineUnsupportedRealType(arr->dataType(), i, "output", o)) {
              return false;
            }
            std::vector<LongType> dimensions(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
            const DataType outputBindingDataType = bindingDataType(arr->dataType());
            compiled.outputMappings.push_back({outIdx, calibratedOutputs[static_cast<size_t>(o)], true,
                                               arr->dataType(), outputBindingDataType, std::move(dimensions)});
          }
        }
        compiled.centralMembers.push_back({i, calibratedDispatch,
                                           kernelspec::compilationSlotDescriptor(calibratedDispatch)});
        compiled.emittedSourceSlots.push_back(i);
        // The vendor ABI is part of the program identity: a calibrated row's
        // CONV_2D statement must produce a distinct artifact digest from the
        // same row's f32 BATCH_MATMUL (which this segment never emits).
        programDigest.mixString("nnapi-calibrated-q4k-conv-v1");
        programDigest.mixString(calibratedDispatch.slot.sArgs.empty()
                                    ? ""
                                    : calibratedDispatch.slot.sArgs.front());
        continue;  // the calibrated row is fully emitted; the generic lane path is reserved for other rows
      }
    }

    // Every declared output must resolve to a live framework array before
    // emission (emitNnapiKernelDispatch derives output storage/shape from
    // the dispatch itself, so this loop no longer accumulates a separate
    // outputs vector for it -- only validates that every output slot is
    // backed by an array downstream code can dereference).
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      const int outIdx = slots[i].wiring.outputSlotIndices[o];
      NDArray* arr = outIdx >= 0 && outIdx < totalOutputSlots && outputSlots ? outputSlots[outIdx] : nullptr;
      if (!arr) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: missing lane output %d for slot %d (%s)",
                 o, i, slots[i].ident.opName.c_str());
        return failBuild(i, "buildModel missing lane output " + std::to_string(o));
      }
    }

    std::string laneReason;
    auto boundSlot = kernelspec::describeSlot(nnapiDeviceProfile_, slots, i, totalSlots,
                                              outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
    // Describe the actual NNAPI operand ABI, including the checked boundary
    // representation above. The central dispatcher still resolves every
    // expression, addressing rule, compute type and storage boundary once.
    // laneInputs[].type is the live array's dtype (or the INT32 an index read's
    // ids bind as), never a storage-view type: describeSlot leaves every operand
    // un-viewed, and the dispatchSlot call below re-derives each equal-width
    // bitcast's views from these plain types, so this overwrite cannot erase one.
    for (size_t input = 0; input < laneInputs.size(); ++input) {
      boundSlot.inputs.at(input).type = laneInputs[input].type;
      boundSlot.inputs.at(input).shape = laneInputs[input].shape;
    }
    const auto dispatch = kernelspec::dispatchSlot(boundSlot);
    // A source holds ONE operand, typed once. Central range admission
    // (storageRetypeEdgeRejection) admits no range in which one value is read at two
    // types, and the range check above re-asserts it for this build, so every
    // reader of a source here reads it as the type its operand was declared with.
    // This asserts that admission held for the range this builder was given; it is
    // not where a retype is decided, and a failure converts nothing -- NNAPI has no
    // reinterpret operation (CAST is numeric), the planner owns the cut.
    for (size_t input = 0; input < laneInputs.size() && input < dispatch.slot.inputs.size(); ++input) {
      if (!laneInputs[input].bound) continue;
      const int srcIdx = slots[i].wiring.inputSourceIndices[input];
      const bool wantsView = dispatch.slot.inputs[input].liveType != DataType::UNKNOWN;
      if (wantsView == (viewedOperandSources.count(srcIdx) != 0)) continue;
      DSP_DIAG(COMPILE,
               "NnapiGraphBackend: slot %d (%s) input %zu reads source %d as a %s but its operand is "
               "typed as a %s; range admission (storageRetypeEdgeRejection) must have cut this edge, and NNAPI "
               "cannot reinterpret an operand's storage",
               i, slots[i].ident.opName.c_str(), input, srcIdx, wantsView ? "storage view" : "plain dtype",
               wantsView ? "plain dtype" : "storage view");
      return false;
    }
    const size_t memberIndex = compiled.centralMembers.size();
    for (size_t state = 0; state < dispatch.runtimeState.size(); ++state) {
      const auto& descriptor = dispatch.runtimeState[state];
      uint32_t operand = 0;
      if (!addOperandDescriptor(descriptor.type, descriptor.shape, &operand)) {
        DSP_DIAG(COMPILE, "NNAPI runtime operand has no exact storage ABI slot=%d state=%zu", i, state);
        return false;
      }
      compiled.runtimeBindings.push_back({memberIndex, state, operand});
      laneInputs.push_back({operand, descriptor.type, descriptor.shape});
    }
    std::string programFingerprint;
    std::vector<uint32_t> laneOutputOperands =
        emitNnapiKernelDispatch(dispatch, ctx, laneInputs, laneReason, &programFingerprint);
    programDigest.mixString(programFingerprint);
    if (laneOutputOperands.empty()) {
      DSP_DIAG(COMPILE, "NnapiGraphBackend: slot %d (%s) is not emitted from its KernelSpec body: %s", i,
               slots[i].ident.opName.c_str(), laneReason.c_str());
      return failBuild(i, "buildModel emitNnapiKernelDispatch failed: " + laneReason);
    }

    if (laneOutputOperands.size() != static_cast<size_t>(slots[i].wiring.numOutputs)) {
      DSP_DIAG(COMPILE,
               "NnapiGraphBackend: slot %d (%s) produced %zu operands for %d declared outputs", i,
               slots[i].ident.opName.c_str(), laneOutputOperands.size(), slots[i].wiring.numOutputs);
      return failBuild(i, "buildModel output operand count mismatch: produced=" +
                              std::to_string(laneOutputOperands.size()) +
                              " declared=" + std::to_string(slots[i].wiring.numOutputs));
    }
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      const int outIdx = slots[i].wiring.outputSlotIndices[o];
      // UINT32_MAX is an output the plan elided (ADR-0141, emitNnapiKernelDispatch): no boundary exposes it.
      if (laneOutputOperands[static_cast<size_t>(o)] == std::numeric_limits<uint32_t>::max()) continue;
      sourceToOperand[outIdx] = laneOutputOperands[static_cast<size_t>(o)];
      // A storage-view output is produced as its kernel operand type (the
      // signed integer of the live array's width): the lane's result operand
      // carries those bits and executeSegment stages them into the live array
      // as raw bytes.
      const bool outputView = static_cast<size_t>(o) < dispatch.slot.outputs.size() &&
                              dispatch.slot.outputs[static_cast<size_t>(o)].liveType != DataType::UNKNOWN;
      if (outputView) viewedOperandSources.insert(outIdx);
      if (externalOutputSet.count(outIdx)) {
        NDArray* arr = outputSlots[outIdx];
        if (outputView && !kernelspec::operandBindsLive(dispatch.slot.outputs[static_cast<size_t>(o)],
                                                        arr->dataType())) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: slot %d (%s) output %d array dtype %d does not bind its storage view",
                   i, slots[i].ident.opName.c_str(), o, static_cast<int>(arr->dataType()));
          return false;
        }
        if (!outputView && declineUnsupportedRealType(arr->dataType(), i, "output", o)) {
          return false;
        }
        std::vector<LongType> dimensions(arr->shapeOf(), arr->shapeOf() + arr->rankOf());
        const DataType outputBindingDataType = bindingDataType(
            outputView ? dispatch.slot.outputs[static_cast<size_t>(o)].type : arr->dataType());
        if (outputView && outputBindingDataType == DataType::UNKNOWN) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: slot %d (%s) output %d storage view has no NNAPI tensor representation", i,
                   slots[i].ident.opName.c_str(), o);
          return false;
        }
        compiled.outputMappings.push_back({outIdx, laneOutputOperands[static_cast<size_t>(o)], true,
                                           arr->dataType(), outputBindingDataType, std::move(dimensions)});
      }
    }
    compiled.centralMembers.push_back({i, dispatch, kernelspec::compilationSlotDescriptor(dispatch)});
    compiled.emittedSourceSlots.push_back(i);
  }

  // Phase 3: Publish distinct operation-produced model outputs. Central
  // programs may forward an input or constant without emitting an operation;
  // NNAPI forbids using an operand as both a model input and model output.
  // An identity RESHAPE creates only the required ABI output handle, with no
  // row/operation classification or changes to the central program's math.
  std::unordered_set<uint32_t> publishedOutputOperands;
  for (auto& mapping : compiled.outputMappings) {
    if (operationOutputOperands.count(mapping.operand) == 0 ||
        publishedOutputOperands.count(mapping.operand) != 0) {
      std::vector<LongType> dimensions = mapping.dimensions;
      // Scalars use the same [1] tensor representation as addOperand.
      if (dimensions.empty()) dimensions.push_back(1);
      for (LongType dimension : dimensions) {
        if (dimension <= 0 || dimension > std::numeric_limits<int32_t>::max()) return false;
      }
      // CompiledModel::BoundaryTransform::DEQUANTIZE_ASYMM_SIGNED was the
      // signed-pointwise/Q4_K compiled-boundary dequantize path. No
      // OperandMapping is ever constructed with that transform, so this
      // always declares a plain operand at the mapping's bound dtype.
      uint32_t outputOperand = 0;
      const int32_t outputCode = toNnapiOperandType(mapping.bindingDataType);
      if (!addRawOperandDescriptor(outputCode, dimensions, 0.0f, 0, &outputOperand))
        return false;
      NnapiKernelExprContext ctx;
      ctx.model = model;
      ctx.operationSourceSlots = &operationSourceSlots;
      ctx.operationTypes = operationTypes;
      ctx.operationOutputOperands = &operationOutputOperands;
      ctx.sourceSlot = findProducerSlot(slots, endSlot + 1, mapping.sourceIndex);
      if (ctx.sourceSlot < startSlot || ctx.sourceSlot > endSlot)
        return failBuild(startSlot, "buildModel Phase 3 producer slot out of range");
      if (outputCode == ANEURALNETWORKS_TENSOR_BOOL8) {
        // RESHAPE has no TENSOR_BOOL8 signature; LOGICAL_AND(x, x) is the exact boolean identity.
        if (ctx.addOperation(ANEURALNETWORKS_LOGICAL_AND, {mapping.operand, mapping.operand}, {outputOperand}) !=
            ANEURALNETWORKS_NO_ERROR)
          return failBuild(ctx.sourceSlot, "buildModel Phase 3 BOOL8 LOGICAL_AND output publication failed");
        mapping.operand = outputOperand;
        publishedOutputOperands.insert(mapping.operand);
        continue;
      }
      vectorStorage.emplace_back(dimensions.begin(), dimensions.end());
      uint32_t shapeOperand = 0;
      if (!addRawOperandDescriptor(ANEURALNETWORKS_TENSOR_INT32,
                                   {static_cast<LongType>(dimensions.size())}, 0.0f, 0, &shapeOperand) ||
          ANeuralNetworksModel_setOperandValue(model, shapeOperand, vectorStorage.back().data(),
                                               vectorStorage.back().size() * sizeof(int32_t)) !=
              ANEURALNETWORKS_NO_ERROR)
        return failBuild(ctx.sourceSlot, "buildModel Phase 3 RESHAPE shape operand failed");
      if (ctx.addOperation(ANEURALNETWORKS_RESHAPE, {mapping.operand, shapeOperand}, {outputOperand}) !=
              ANEURALNETWORKS_NO_ERROR)
        return failBuild(ctx.sourceSlot, "buildModel Phase 3 RESHAPE output publication failed");
      mapping.operand = outputOperand;
    }
    publishedOutputOperands.insert(mapping.operand);
  }

  // Identify model inputs and outputs only after publication is complete.
  std::vector<uint32_t> modelInputs;
  for (auto& m : compiled.inputMappings) {
    modelInputs.push_back(m.operand);
  }

  for (const auto& binding : compiled.runtimeBindings) modelInputs.push_back(binding.operand);

  std::vector<uint32_t> modelOutputs;
  for (auto& m : compiled.outputMappings) {
    modelOutputs.push_back(m.operand);
  }

  if (modelOutputs.empty()) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: no external outputs found for segment [%d-%d]",
              startSlot, endSlot);
    return failBuild(startSlot, "buildModel no external outputs found");
  }

  kernelspec::ContentDigest256 modelIoDigest;
  modelIoDigest.mixString("nnapi-model-io-v1");
  modelIoDigest.mixString(compiled.backendCacheAbi);
  modelIoDigest.mixString(compiled.requestedOutputIdentity);
  auto mixMapping = [&](const CompiledModel::OperandMapping& mapping) {
    modelIoDigest.mixValue(mapping.sourceIndex);
    modelIoDigest.mixValue(mapping.operand);
    modelIoDigest.mixValue(mapping.isOutput);
    modelIoDigest.mixValue(mapping.sourceDataType);
    modelIoDigest.mixValue(mapping.bindingDataType);
    const int dimensionCount = static_cast<int>(mapping.dimensions.size());
    modelIoDigest.mixValue(dimensionCount);
    for (LongType dimension : mapping.dimensions) {
      modelIoDigest.mixValue(dimension);
    }
    modelIoDigest.mixValue(mapping.boundaryTransform);
    modelIoDigest.mixValue(mapping.quantizationScale);
    modelIoDigest.mixValue(mapping.quantizationZeroPoint);
    modelIoDigest.mixValue(mapping.calibrationAbsoluteMaximum);
  };
  for (const auto& mapping : compiled.inputMappings) mixMapping(mapping);
  for (const auto& mapping : compiled.outputMappings) mixMapping(mapping);
  for (const auto& binding : compiled.runtimeBindings) {
    modelIoDigest.mixValue(binding.member); modelIoDigest.mixValue(binding.state); modelIoDigest.mixValue(binding.operand);
    const auto& dispatch = compiled.centralMembers.at(binding.member).dispatch;
    modelIoDigest.mixValue(kernelspec::runtimeStateContent(dispatch, binding.state));
    modelIoDigest.mixValue(kernelspec::runtimeStateIArgOrdinal(dispatch, binding.state));
    modelIoDigest.mixValue(dispatch.runtimeState.at(binding.state).type);
  }
  compiled.modelIoIdentity = modelIoDigest.hex();
  kernelspec::ContentDigest256 completeArtifactDigest;
  completeArtifactDigest.mixString(compiled.backendCacheAbi);
  completeArtifactDigest.mixString(compiled.loweringCacheIdentity);
  completeArtifactDigest.mixString(programDigest.hex());
  completeArtifactDigest.mixString(compiled.modelIoIdentity);
  completeArtifactDigest.mixString(compiled.compilationIdentity);
  completeArtifactDigest.mixString(selectedDeviceName_);
  completeArtifactDigest.mixString(selectedDeviceVersion_);
  completeArtifactDigest.mixValue(selectedDeviceType_);
  completeArtifactDigest.mixValue(selectedDeviceFeatureLevel_);
  completeArtifactDigest.mixValue(apiLevel_);
  completeArtifactDigest.mixValue(compiled.compilationPreference);
  compiled.loweringCacheIdentity = completeArtifactDigest.hex();
  DSP_DIAG(COMPILE,
           "NNAPI_MODEL_IO_IDENTITY seg[%d-%d] requested=%s model_io=%s "
           "artifact=%s inputs=%zu outputs=%zu",
           startSlot, endSlot, compiled.requestedOutputIdentity.c_str(),
           compiled.modelIoIdentity.c_str(),
           compiled.loweringCacheIdentity.c_str(),
           compiled.inputMappings.size(), compiled.outputMappings.size());

  int result = ANeuralNetworksModel_identifyInputsAndOutputs(
      model,
      static_cast<uint32_t>(modelInputs.size()), modelInputs.data(),
      static_cast<uint32_t>(modelOutputs.size()), modelOutputs.data());

  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: identifyInputsAndOutputs failed: %s (%d)",
             nnapiStatusName(result), result);
    return failBuild(startSlot, std::string("buildModel identifyInputsAndOutputs failed: ") +
                                    nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }

  // Do not relax FLOAT32 operands to FLOAT16 or convert unsupported BF16
  // storage to FLOAT32. Reductions and normalization require their declared
  // range, storage and precision. Relaxing
  // the complete model here changes logits while still reporting a successful
  // accelerator execution.
  // ADR-0184 decision 5: the translation states every numeric knob the vendor
  // exposes, so the FLOAT32 computation precision is set, never defaulted.
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 28
  result = ANeuralNetworksModel_relaxComputationFloat32toFloat16(model, false);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: relaxComputationFloat32toFloat16(false) failed: %s (%d)",
             nnapiStatusName(result), result);
    return failBuild(startSlot, std::string("buildModel relaxComputationFloat32toFloat16(false) failed: ") +
                                    nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }
#endif
  result = ANeuralNetworksModel_finish(model);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: model finish failed: %s (%d)",
             nnapiStatusName(result), result);
    return failBuild(startSlot, std::string("buildModel ANeuralNetworksModel_finish failed: ") +
                                    nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }
  // NNAPI exposes an opaque model/compilation, not an exportable binary ID.
  // Keep a distinct live model-instance receipt; the deterministic model/driver
  // digest remains the persistent cache key, without serial-induced misses.
  static std::atomic<uint64_t> nextModelInstance{1};
  compiled.evidenceIdentity = "android.nnapi/" + compiled.loweringCacheIdentity + "/" +
      std::to_string(nextModelInstance.fetch_add(1, std::memory_order_relaxed));
  compiled.publish(kernelspec::CentralLaneEvidenceStage::GENERATED);

  return true;
}

// ─── Compile ────────────────────────────────────────────────────────────────

bool NnapiGraphBackend::compileSegment(GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey,
                                        int totalSlots,
                                        int* requestedOutputSlotIndices,
                                        int numRequestedOutputs) {
  return compileSegmentImpl(nullptr, seg, slots, externalInputs, numExternalInputs,
                            outputSlots, totalOutputSlots, shapeKey, totalSlots,
                            requestedOutputSlotIndices, numRequestedOutputs);
}

bool NnapiGraphBackend::compileSegment(const GraphBackendRequest& request,
                                        GraphSegment& seg, NativeSlot* slots,
                                        NDArray** externalInputs, int numExternalInputs,
                                        NDArray** outputSlots, int totalOutputSlots,
                                        LongType shapeKey, int totalSlots,
                                        int* requestedOutputSlotIndices,
                                        int numRequestedOutputs) {
  return compileSegmentImpl(&request, seg, slots, externalInputs, numExternalInputs,
                            outputSlots, totalOutputSlots, shapeKey, totalSlots,
                            requestedOutputSlotIndices, numRequestedOutputs);
}

bool NnapiGraphBackend::compileSegmentImpl(const GraphBackendRequest* request,
                                            GraphSegment& seg, NativeSlot* slots,
                                            NDArray** externalInputs, int numExternalInputs,
                                            NDArray** outputSlots, int totalOutputSlots,
                                            LongType shapeKey,
                                            int totalSlots,
                                            int* requestedOutputSlotIndices,
                                            int numRequestedOutputs) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;
  // Every decline below returns before this build publishes its own audit; the
  // previous segment's must not be reported as this one's.
  lastCompilationAudit_.clear();
  auto failCompile = [&](int failingSlot, const std::string& reason) -> bool {
    CompilationAuditEntry entry;
    entry.slotIndex = failingSlot;
    if (slots != nullptr && failingSlot >= 0 && (totalSlots <= 0 || failingSlot < totalSlots)) {
      entry.opName = slots[failingSlot].ident.opName;
    }
    entry.wasCompiled = false;
    entry.isNativeHandled = false;
    entry.reason = reason;
    lastCompilationAudit_.set({std::move(entry)});
    return false;
  };
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot || (totalSlots > 0 && endSlot >= totalSlots)) {
    DSP_DIAG(COMPILE, "NNAPI compile rejected invalid slot range [%d-%d] total=%d", startSlot, endSlot, totalSlots);
    return failCompile(startSlot >= 0 ? startSlot : 0,
                       "NNAPI compile rejected invalid slot range [" + std::to_string(startSlot) + "-" +
                           std::to_string(endSlot) + "] total=" + std::to_string(totalSlots));
  }
  DSP_DIAG(COMPILE, "NNAPI_PHASE compile_admission_begin seg[%d-%d] source_slots=%d shapeKey=%lld",
            startSlot, endSlot, endSlot - startSlot + 1,
            static_cast<long long>(shapeKey));
  const int segmentOps = endSlot - startSlot + 1;
  if (segmentOps > kMaxNnapiSegmentOps) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: compile admission rejected seg[%d-%d]: %d ops exceeds bounded limit %d; explicit replay",
             startSlot, endSlot, segmentOps, kMaxNnapiSegmentOps);
    return failCompile(startSlot, "NNAPI compile segment size " + std::to_string(segmentOps) +
                                      " exceeds bounded limit " + std::to_string(kMaxNnapiSegmentOps));
  }
  const std::string currentCompilationIdentity = compilationIdentity(nnapiDeviceProfile_, slots,
      startSlot, endSlot, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs);
  const std::string currentRequestedOutputIdentity =
      makeRequestedOutputIdentity(requestedOutputSlotIndices,
                                  numRequestedOutputs);
  const uint64_t cacheGenerationAtStart = compiledArtifacts_.beginBuild();

  // hasQ4KLowering now comes from the central calibrated-contraction
  // describer (kernelspec::describeCalibratedContraction), not a
  // hardcoded false: it is true exactly when this segment holds a MATMUL
  // row the central KernelSpec recognizes as a finalized calibrated
  // contraction over a packed GGML weight. buildModel's slot loop selects
  // the same central metadata per slot (nnapiCalibratedAdmission /
  // nnapiCalibratedCall through the lane's CALIBRATED_CONTRACT/1 CONV_2D
  // mapping) and emits buildQ4KConvOperation's vendor binding for the row,
  // so a labelled row whose emission fails is a named decline (below),
  // never a silent f32 BATCH_MATMUL. currentSourceWeightIdentity stays the
  // row's central contract identity: it keys artifact reuse and the audit.
  bool hasQ4KLowering = false;
  std::string currentSourceWeightIdentity;
  for (int slotIndex = startSlot; slotIndex <= endSlot && !hasQ4KLowering; ++slotIndex) {
    const kernelspec::RowDispatch slotDispatch = kernelspec::dispatchSlot(
        nnapiDeviceProfile_, slots, slotIndex, totalSlots, outputSlots, totalOutputSlots, externalInputs,
        numExternalInputs);
    const kernelspec::CalibratedContractionContract contract =
        kernelspec::describeCalibratedContraction(slotDispatch);
    if (contract.supported()) {
      hasQ4KLowering = true;
      currentSourceWeightIdentity = contract.identity;
    }
  }
  const std::string currentSourceLoweringIdentity;
  const bool hasCalibratedLowering = hasQ4KLowering;

  // Reuse is deliberately scoped to this exact GraphSegment. Slot ranges and
  // shape keys are not model identities and must never cross-hit another plan.
  if (seg.compiledGraphBackendArtifactOwner == this &&
      seg.compiledGraphBackendArtifactShapeKey == shapeKey &&
      seg.compiledGraphBackendArtifact) {
    auto existing = std::static_pointer_cast<CompiledModel>(
        seg.compiledGraphBackendArtifact);
    std::lock_guard<std::mutex> existingArtifactLock(
        existing->executionMutex);
    if (existing->valid && existing->startSlot == startSlot &&
        existing->endSlot == endSlot &&
        existing->deviceProfileIdentity == nnapiDeviceProfile_.profileKey() &&
        existing->compilationIdentity == currentCompilationIdentity &&
        existing->compilationPreference == preference_ &&
        existing->requestedOutputIdentity ==
            currentRequestedOutputIdentity &&
        (!hasCalibratedLowering ||
         (existing->sourceLoweringIdentity == currentSourceLoweringIdentity &&
          (!hasQ4KLowering ||
           existing->sourceWeightIdentity == currentSourceWeightIdentity)))) {
      lastCompilationAudit_.set(existing->compilationAudit);
      existing->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
      DSP_DIAG(COMPILE,
               "NNAPI_PHASE compile_segment_hit seg[%d-%d] cache_identity=%s "
               "source_weight_identity=%s source_lowering_identity=%s",
               startSlot, endSlot,
               existing->loweringCacheIdentity.empty()
                   ? "direct"
                   : existing->loweringCacheIdentity.c_str(),
               existing->sourceWeightIdentity.empty()
                   ? "runtime-input"
                   : existing->sourceWeightIdentity.c_str(),
               existing->sourceLoweringIdentity.empty()
                   ? "direct"
                   : existing->sourceLoweringIdentity.c_str());
      return true;
    }
    if (hasCalibratedLowering) {
      DSP_DIAG(COMPILE,
               "NNAPI_CALIBRATED_ARTIFACT_CACHE_MISS seg[%d-%d] "
               "previous_weight=%s current_weight=%s "
               "previous_lowering=%s current_lowering=%s",
               startSlot, endSlot,
               existing->sourceWeightIdentity.empty()
                   ? "none"
                   : existing->sourceWeightIdentity.c_str(),
               currentSourceWeightIdentity.c_str(),
               existing->sourceLoweringIdentity.empty()
                   ? "none"
                   : existing->sourceLoweringIdentity.c_str(),
               currentSourceLoweringIdentity.c_str());
    }
  }

  // Create NNAPI model
  DSP_DIAG(COMPILE, "NNAPI_PHASE model_create_begin seg[%d-%d]", startSlot, endSlot);
  ANeuralNetworksModel* model = nullptr;
  int result = ANeuralNetworksModel_create(&model);
  if (result != ANEURALNETWORKS_NO_ERROR || !model) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: failed to create model: %s (%d)",
             nnapiStatusName(result), result);
    return failCompile(startSlot, std::string("ANeuralNetworksModel_create failed: ") +
                                      nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }

  auto compiled = std::make_shared<CompiledModel>();
  // Own the model before any semantic emission can throw. Constant pools
  // remain alive until invalidate() releases the model on every exit path.
  compiled->model = model;
  compiled->startSlot = startSlot;
  compiled->endSlot = endSlot;
  compiled->shapeKey = shapeKey;
  compiled->requestedOutputIdentity = currentRequestedOutputIdentity;
  compiled->deviceProfileIdentity = nnapiDeviceProfile_.profileKey();
  compiled->compilationIdentity = currentCompilationIdentity;
  compiled->compilationPreference = preference_;
  // Fixes the cache-identity bug where a calibrated artifact's own
  // sourceWeightIdentity/sourceLoweringIdentity were left at their
  // default-constructed empty string, so the reuse check a few hundred lines
  // above this (`existing->sourceLoweringIdentity == currentSourceLoweringIdentity`
  // / `existing->sourceWeightIdentity == currentSourceWeightIdentity`) could
  // never match a non-empty current identity and a calibrated segment always
  // missed the cache.
  compiled->sourceWeightIdentity = currentSourceWeightIdentity;
  compiled->sourceLoweringIdentity = currentSourceLoweringIdentity;
  // Label semantics: hasQ4KLowering true AND the Q4K CONV_2D emitted must
  // coincide. buildModel fails the segment on any calibrated decline, so a
  // compiled artifact with a non-empty identity always carries the emitted
  // CONV_2D and its converted constants (compiled.q4kConstants), and a
  // reused artifact matches on the same identity (the reuse condition above).
  compiled->emittedCalibratedIdentity = currentSourceWeightIdentity;

  // Build the model graph
  DSP_DIAG(COMPILE, "NNAPI_PHASE model_build_begin seg[%d-%d]", startSlot, endSlot);
  std::vector<int> operationSourceSlots;
  std::vector<ANeuralNetworksOperationType> operationTypes;
  std::string buildFailureReason;
  int buildFailureSlot = startSlot;
  if (!buildModel(model, *compiled, slots, startSlot, endSlot,
                  externalInputs, numExternalInputs,
                  outputSlots, totalOutputSlots, totalSlots,
                  requestedOutputSlotIndices, numRequestedOutputs,
                  operationSourceSlots, &operationTypes,
                  &buildFailureReason, &buildFailureSlot)) {
    return failCompile(buildFailureSlot,
                       buildFailureReason.empty() ? "NNAPI buildModel returned false" : buildFailureReason);
  }
  DSP_DIAG(COMPILE, "NNAPI_PHASE model_build_done seg[%d-%d] inputs=%d outputs=%d",
            startSlot, endSlot,
            static_cast<int>(compiled->inputMappings.size()),
            static_cast<int>(compiled->outputMappings.size()));

  // Compile the model. Every build classifies the finished model against the
  // device resolveRequiredAcceleratorDevice() selected and pins compilation to
  // that exact device. ANeuralNetworksCompilation_create() is intentionally
  // forbidden here because Android may otherwise partition or fall back to a
  // CPU NNAPI implementation.
  DSP_DIAG(COMPILE, "NNAPI_PHASE compilation_create_begin seg[%d-%d]", startSlot, endSlot);
  ANeuralNetworksCompilation* compilation = nullptr;
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (requiredDevice_ == nullptr) {
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_COMPILE_REJECTED seg[%d-%d] required=%s reason=device_not_selected",
             startSlot, endSlot,
             requiredDeviceName_.empty() ? "first-accelerator-else-gpu" : requiredDeviceName_.c_str());
    return failCompile(startSlot, "NNAPI required device not selected (" +
                                      (requiredDeviceName_.empty() ? std::string("first-accelerator-else-gpu")
                                                                   : requiredDeviceName_) +
                                      ")");
  }

  const ANeuralNetworksDevice* devices[] = {requiredDevice_};
  const int operationCount = static_cast<int>(operationSourceSlots.size());
  if (operationCount <= 0) {
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_CLASSIFICATION_FAILED seg[%d-%d] reason=no_emitted_operations",
             startSlot, endSlot);
    return failCompile(startSlot, "NNAPI model emitted 0 operations");
  }
  bool* supportedOperations = new bool[static_cast<size_t>(operationCount)]();
  result = ANeuralNetworksModel_getSupportedOperationsForDevices(
      model, devices, 1, supportedOperations);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    delete[] supportedOperations;
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_CLASSIFICATION_FAILED seg[%d-%d] device=%s status=%s (%d)",
             startSlot, endSlot, selectedDeviceName_.c_str(),
             nnapiStatusName(result), result);
    return failCompile(startSlot, "NNAPI getSupportedOperationsForDevices failed on device '" +
                                      selectedDeviceName_ + "': " + nnapiStatusName(result) + " (" +
                                      std::to_string(result) + ")");
  }

  int supportedCount = 0;
  int firstUnsupportedSlot = startSlot;
  std::vector<int32_t> unsupportedOpcodes;
  for (int operationIndex = 0; operationIndex < operationCount; ++operationIndex) {
    if (supportedOperations[operationIndex]) {
      ++supportedCount;
      continue;
    }
    const int slotIndex = operationSourceSlots[static_cast<size_t>(operationIndex)];
    if (supportedCount == operationIndex) firstUnsupportedSlot = slotIndex;
    if (static_cast<size_t>(operationIndex) < operationTypes.size()) {
      const int32_t code = static_cast<int32_t>(operationTypes[static_cast<size_t>(operationIndex)]);
      if (std::find(unsupportedOpcodes.begin(), unsupportedOpcodes.end(), code) == unsupportedOpcodes.end()) {
        unsupportedOpcodes.push_back(code);
      }
    }
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_UNSUPPORTED_OPERATION device=%s slot=%d op=%s",
             selectedDeviceName_.c_str(), slotIndex,
             slots[slotIndex].ident.opName.c_str());
  }
  DSP_DIAG(COMPILE,
           "NNAPI_DEVICE_CLASSIFICATION device=%s seg[%d-%d] supported=%d total=%d",
           selectedDeviceName_.c_str(), startSlot, endSlot,
           supportedCount, operationCount);
  delete[] supportedOperations;
  if (supportedCount != operationCount) {
    std::string opcodes;
    for (size_t k = 0; k < unsupportedOpcodes.size(); ++k) {
      if (k != 0) opcodes += ',';
      opcodes += std::to_string(unsupportedOpcodes[k]);
    }
    return failCompile(firstUnsupportedSlot,
                       "NNAPI device '" + selectedDeviceName_ + "' supported " +
                           std::to_string(supportedCount) + "/" + std::to_string(operationCount) +
                           " ops [rejected_opcodes=" + opcodes + "]");
  }

  result = ANeuralNetworksCompilation_createForDevices(model, devices, 1, &compilation);
#else
  DSP_DIAG(COMPILE, "NNAPI_DEVICE_COMPILE_REJECTED seg[%d-%d] reason=api_below_29", startSlot, endSlot);
  return failCompile(startSlot, "NNAPI device compilation requires Android API >= 29");
#endif
  if (result != ANEURALNETWORKS_NO_ERROR || !compilation) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: failed to create compilation for device '%s': %s (%d)",
             selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
             nnapiStatusName(result), result);
    return failCompile(startSlot, "NNAPI createForDevices failed on device '" +
                                      (selectedDeviceName_.empty() ? std::string("nnapi-default")
                                                                   : selectedDeviceName_) +
                                      "': " + nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }
  compiled->compilation = compilation;

  result = ANeuralNetworksCompilation_setPreference(compilation, compiled->compilationPreference);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE, "NNAPI compilation preference rejected preference=%d status=%s (%d)",
             compiled->compilationPreference, nnapiStatusName(result), result);
    return failCompile(startSlot, "NNAPI setPreference(" + std::to_string(compiled->compilationPreference) +
                                      ") failed: " + nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }

  ReplayCacheEntry persistentCacheEntry;
  ReplayCacheDeviceKey persistentCacheDevice;
  bool persistentCacheConfigured = false;
  bool persistentCacheCandidate = false;

#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (request != nullptr &&
      !request->deviceCompilationCacheDirectory.empty() &&
      !request->deviceCompilationCacheModelKey.empty()) {
    const auto cacheToken = makeNnapiCacheToken(
        request->deviceCompilationCacheModelKey, startSlot, endSlot, shapeKey);
    auto loweringAwareCacheToken = cacheToken;
    // The driver compiles the segment's constant operands into its cached
    // artifact, so the weights they were read from are part of its identity:
    // without them a context binding different parameters under the same model
    // key would be served the previous weights' compilation.
    if (!compiled->sourceWeightIdentity.empty()) {
      mixNnapiCacheToken(loweringAwareCacheToken,
                         compiled->sourceWeightIdentity);
    }
    if (!compiled->loweringCacheIdentity.empty()) {
      mixNnapiCacheToken(loweringAwareCacheToken,
                         compiled->loweringCacheIdentity);
      DSP_DIAG(COMPILE,
               "NNAPI_DEVICE_CACHE_IDENTITY device=%s seg[%d-%d] abi=%s "
               "identity=%s source_weight=%s",
               selectedDeviceName_.empty() ? "nnapi-default"
                                           : selectedDeviceName_.c_str(),
               startSlot, endSlot, compiled->backendCacheAbi.c_str(),
               compiled->loweringCacheIdentity.c_str(),
               compiled->sourceWeightIdentity.c_str());
    }
    kernelspec::ContentDigest256 deviceIdentity;
    deviceIdentity.mixString(selectedDeviceName_.empty() ? "nnapi-default"
                                                          : selectedDeviceName_);
    deviceIdentity.mixString(selectedDeviceVersion_.empty() ? "unknown"
                                                             : selectedDeviceVersion_);
    deviceIdentity.mixValue(selectedDeviceType_);
    deviceIdentity.mixValue(selectedDeviceFeatureLevel_);
    deviceIdentity.mixValue(apiLevel_);
    deviceIdentity.mixString(compiled->backendCacheAbi);
    const std::string deviceFingerprint = deviceIdentity.hex();
    persistentCacheDevice = ReplayCacheDeviceKey(
        modelparallel::DeviceType::ACCELERATOR,
        selectedDeviceIndex_ >= 0 ? selectedDeviceIndex_ : 0,
        deviceFingerprint);
    auto& replayCache = ReplayCacheManager::getInstance();
    const bool cacheRootAccepted = replayCache.configureCacheRoot(
        request->deviceCompilationCacheDirectory);
    const std::string driverCacheDirectory = cacheRootAccepted
        ? replayCache.getOrCreateBackendCacheDir(persistentCacheDevice,
                                                 "nnapi-driver")
        : "";
    const std::string artifactIdentity =
        nnapiCacheTokenHex(loweringAwareCacheToken);
    persistentCacheCandidate = replayCache.findEntry(
        persistentCacheDevice, artifactIdentity, nullptr);
    DSP_DIAG(COMPILE,
             "NNAPI_DSP_CACHE_CANDIDATE device=%s seg[%d-%d] metadata=%s identity=%s",
             selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
             startSlot, endSlot, persistentCacheCandidate ? "hit" : "miss",
             artifactIdentity.c_str());
    if (driverCacheDirectory.empty()) {
      DSP_DIAG(COMPILE,
               "NNAPI_DEVICE_CACHE_REJECTED device=%s seg[%d-%d] reason=dsp_cache_directory",
               selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
               startSlot, endSlot);
    } else {
      const int cacheStatus = ANeuralNetworksCompilation_setCaching(
          compilation, driverCacheDirectory.c_str(),
          loweringAwareCacheToken.data());
      if (cacheStatus == ANEURALNETWORKS_NO_ERROR) {
        persistentCacheConfigured = true;
        persistentCacheEntry.schemaVersion = 1;
        persistentCacheEntry.cacheKey = compactNnapiCacheKey(artifactIdentity);
        persistentCacheEntry.artifactIdentity = artifactIdentity;
        persistentCacheEntry.modelKey = request->deviceCompilationCacheModelKey;
        persistentCacheEntry.startSlot = startSlot;
        persistentCacheEntry.endSlot = endSlot;
        persistentCacheEntry.shapeKey = shapeKey;
        persistentCacheEntry.backendName = name();
        persistentCacheEntry.backendCacheAbi = compiled->backendCacheAbi;
        persistentCacheEntry.deviceFingerprint = deviceFingerprint;
        persistentCacheEntry.workspaceHint = 0;
        persistentCacheEntry.numCaptureBuffers = 0;
        persistentCacheEntry.timestamp = static_cast<int64_t>(std::time(nullptr));
        persistentCacheEntry.deviceCachingConfigured = true;
        DSP_DIAG(COMPILE,
                 "NNAPI_DEVICE_CACHE_CONFIGURED device=%s seg[%d-%d] directory=%s",
                 selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
                 startSlot, endSlot,
                 driverCacheDirectory.c_str());
      } else {
        // Driver caching is an optimization. A vendor or filesystem rejection must
        // not make an otherwise valid accelerator compilation unusable.
        DSP_DIAG(COMPILE,
                 "NNAPI_DEVICE_CACHE_REJECTED device=%s seg[%d-%d] status=%s (%d)",
                 selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
                 startSlot, endSlot, nnapiStatusName(cacheStatus), cacheStatus);
      }
    }
  }
#endif

  DSP_DIAG(COMPILE, "NNAPI_PHASE compilation_finish_begin seg[%d-%d]", startSlot, endSlot);
  result = ANeuralNetworksCompilation_finish(compilation);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: compilation finish failed: %s (%d)",
             nnapiStatusName(result), result);
    return failCompile(startSlot, "NNAPI compilation finish failed on device '" +
                                      (selectedDeviceName_.empty() ? std::string("nnapi-default")
                                                                   : selectedDeviceName_) +
                                      "': " + nnapiStatusName(result) + " (" + std::to_string(result) + ")");
  }

  compiled->valid = true;
  DSP_DIAG(COMPILE,
           "NNAPI_DEVICE_COMPILATION_COMMITTED device=%s type=%d feature_level=%lld seg[%d-%d]",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           selectedDeviceType_, static_cast<long long>(selectedDeviceFeatureLevel_),
           startSlot, endSlot);
  DSP_DIAG(COMPILE, "NNAPI_PHASE compilation_finish_done seg[%d-%d]", startSlot, endSlot);

  // Every emitted operation was classified against the pinned device and
  // the complete model compiled. Central forwarding/constant programs can
  // publish a valid value without adding an NNAPI operation of their own.
  const std::unordered_set<int> compiledSourceSlots(
      compiled->emittedSourceSlots.begin(), compiled->emittedSourceSlots.end());
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    entry.wasCompiled = compiledSourceSlots.count(i) != 0;
    if (!entry.wasCompiled) {
      entry.reason = "this lane's ExprOp/TensorOp tables do not translate the slot's KernelSpec body";
    }
    compiled->compilationAudit.push_back(entry);
  }
  const bool completeAudit = std::all_of(
      compiled->compilationAudit.begin(), compiled->compilationAudit.end(),
      [](const CompilationAuditEntry& entry) { return entry.wasCompiled; });
  if (!completeAudit) {
    lastCompilationAudit_.set(compiled->compilationAudit);
    DSP_DIAG(COMPILE,
             "NNAPI_COMPILATION_AUDIT_REJECTED device=%s seg[%d-%d] "
             "reason=uncovered_source_slot",
             selectedDeviceName_.empty() ? "nnapi-default"
                                         : selectedDeviceName_.c_str(),
             startSlot, endSlot);
    return false;
  }

  DSP_DIAG(COMPILE, "NnapiGraphBackend: compiled segment [%d-%d] with %zu inputs, %zu outputs "
           "source_slots=%d nnapi_operations=%zu on API %d",
            startSlot, endSlot,
            compiled->inputMappings.size() + compiled->runtimeBindings.size(),
            compiled->outputMappings.size(),
            endSlot - startSlot + 1, operationSourceSlots.size(), apiLevel_);

  // The segment is the sole strong owner. The singleton keeps weak references
  // only so an explicit global invalidation can still release driver resources.
  uint64_t currentGeneration = 0;
  // The segment hand-off runs under the registry lock: ownedBytes() reads the
  // constant vectors invalidate() releases, so it must not interleave with
  // invalidateCache().
  const bool published = compiledArtifacts_.publishIfCurrent(
      compiled, cacheGenerationAtStart, &currentGeneration, [&]() {
        lastCompilationAudit_.set(compiled->compilationAudit);
        seg.compilationAudit = compiled->compilationAudit;
        seg.setCompiledGraphBackendArtifact(
            this, shapeKey, compiled, compiled->ownedBytes());
        compiled->publish(kernelspec::CentralLaneEvidenceStage::COMPILED);
      });
  if (!published) {
    DSP_DIAG(COMPILE,
             "NNAPI_ARTIFACT_PUBLICATION_CANCELLED seg[%d-%d] "
             "compile_generation=%llu current_generation=%llu",
             startSlot, endSlot,
             static_cast<unsigned long long>(cacheGenerationAtStart),
             static_cast<unsigned long long>(currentGeneration));
    return failCompile(startSlot, "NNAPI artifact publication cancelled by concurrent cache invalidation");
  }

  if (persistentCacheConfigured) {
    const bool metadataSaved = ReplayCacheManager::getInstance().saveEntry(
        persistentCacheDevice, persistentCacheEntry);
    DSP_DIAG(COMPILE,
             "NNAPI_DSP_CACHE_METADATA device=%s seg[%d-%d] candidate=%s saved=%d",
             selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
             startSlot, endSlot, persistentCacheCandidate ? "hit" : "miss",
             metadataSaved ? 1 : 0);
  }

  return true;
}

// ─── Execute ────────────────────────────────────────────────────────────────

Status NnapiGraphBackend::executeSegment(GraphSegment& seg, NativeSlot* slots,
                                          NDArray** externalInputs, int numExternalInputs,
                                          NDArray** outputSlots, int totalOutputSlots,
                                          void* stream) {
  int startSlot = seg.def.startSlot;
  int endSlot = seg.def.endSlot;
  const char* executionDevice =
      selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str();
  if (seg.compiledGraphBackendArtifactOwner != this ||
      !seg.compiledGraphBackendArtifact) {
    return nnapiFailure(
        startSlot, endSlot, executionDevice,
        "NNAPI execution has no segment-owned compiled artifact or the artifact belongs to another backend");
  }
  auto compiledHandle = std::static_pointer_cast<CompiledModel>(
      seg.compiledGraphBackendArtifact);
  CompiledModel* compiled = compiledHandle.get();
  std::lock_guard<std::mutex> artifactExecutionLock(compiled->executionMutex);
  // shapeKey (plus slot range) is the only cache key -- safe because every
  // runtime operand is re-bound into the ANeuralNetworksExecution below on
  // each call rather than cached inside CompiledModel. Any future
  // cross-execution pointer/handle cache here must gate on
  // seg.exec.needsArgRefresh() (GraphSegmentExec, NativeDynamicShapePlan.h
  // ~1426-1486) rather than a new private staleness flag.
  if (!compiled->valid || !compiled->compilation ||
      compiled->startSlot != startSlot || compiled->endSlot != endSlot ||
      compiled->shapeKey != seg.def.shapeKeyState.compiledShapeKey) {
    return nnapiFailure(
        startSlot, endSlot, executionDevice,
        "NNAPI compiled artifact validation failed: valid=" +
            std::to_string(compiled->valid ? 1 : 0) + ", compilation=" +
            std::to_string(compiled->compilation != nullptr ? 1 : 0) +
            ", artifactSlots=" + std::to_string(compiled->startSlot) + "-" +
            std::to_string(compiled->endSlot) + ", artifactShapeKey=" +
            std::to_string(compiled->shapeKey) + ", planShapeKey=" +
            std::to_string(seg.def.shapeKeyState.compiledShapeKey));
  }

  // A mapping whose live dtype differs from its bound dtype with no boundary
  // transform binds a storage view (ADR-0141 "A storage-view operand"): the
  // model operand is the signed integer of the live array's width and the live
  // array's bytes bind as those bits. buildModel records exactly that pair
  // (sourceDataType = the live dtype, bindingDataType = the view type); the
  // INT64 -> INT32 index boundary carries its own transform and is not a view.
  auto isStorageView = [](const CompiledModel::OperandMapping& mapping) {
    return mapping.boundaryTransform == CompiledModel::BoundaryTransform::NONE &&
           mapping.sourceDataType != mapping.bindingDataType;
  };
  // The compiled operand a live array is checked against: the view operand for a
  // storage view, otherwise the plain operand of `plainDataType`.
  auto mappingOperand = [&isStorageView](const CompiledModel::OperandMapping& mapping, DataType plainDataType) {
    kernelspec::SlotOperand operand;
    if (isStorageView(mapping)) {
      operand.type = mapping.bindingDataType;
      operand.liveType = mapping.sourceDataType;
    } else {
      operand.type = plainDataType;
    }
    return operand;
  };

  auto matchesCompiledDescriptor = [](NDArray* array, const kernelspec::SlotOperand& expectedOperand,
                                      const std::vector<LongType>& expectedDimensions) {
    if (!array || !kernelspec::operandBindsLive(expectedOperand, array->dataType()) ||
        static_cast<size_t>(array->rankOf()) != expectedDimensions.size()) {
      return false;
    }
    for (int dimension = 0; dimension < array->rankOf(); dimension++) {
      if (array->sizeAt(dimension) !=
          expectedDimensions[static_cast<size_t>(dimension)]) {
        return false;
      }
    }
    return true;
  };

  if (!seg.exec.segPhase.isSealed() || seg.exec.needsArgRefresh() ||
      seg.exec.needsRuntimeValueRefresh()) {
    if (!compiled->matchesArguments(slots))
      return nnapiFailure(startSlot, endSlot, executionDevice,
                          "NNAPI live arguments differ from the central compilation descriptor");
  }

  auto recordOutputTargetIdentity = [&](const char* stage, uint32_t outputIndex,
                                        int sourceSlot, NDArray* array) {
    if (!DSP_DIAG_ENABLED(VERIFY)) return;
    DataBuffer* dataBuffer = array != nullptr ? array->dataBuffer() : nullptr;
    const bool valid = dataBuffer != nullptr && dataBuffer->isValid();
    DSP_DIAG(
        VERIFY,
        "NNAPI_OUTPUT_TARGET_IDENTITY stage=%s seg[%d-%d] output=%u "
        "source_slot=%d arr=%p db=%p primary=%p special=%p offset=%lld len=%lld",
        stage, startSlot, endSlot, outputIndex, sourceSlot, (void*)array,
        (void*)dataBuffer, valid ? dataBuffer->primary() : nullptr,
        valid ? dataBuffer->special() : nullptr,
        array != nullptr ? static_cast<long long>(array->offset()) : -1LL,
        array != nullptr ? static_cast<long long>(array->lengthOf()) : -1LL);
    if (!valid || outputSlots == nullptr) return;
    const int aliasDetailLimit =
        std::max(0, DspDiagnostics::getInstance().diagDetailLimit());
    int aliasCount = 0;
    int emittedAliasCount = 0;
    for (int aliasSlot = 0; aliasSlot < totalOutputSlots; ++aliasSlot) {
      if (aliasSlot == sourceSlot || outputSlots[aliasSlot] == nullptr) continue;
      if (outputSlots[aliasSlot]->dataBuffer() == dataBuffer) {
        ++aliasCount;
        if (emittedAliasCount < aliasDetailLimit) {
          DSP_DIAG(
              VERIFY,
              "NNAPI_OUTPUT_TARGET_ALIAS stage=%s seg[%d-%d] output=%u "
              "source_slot=%d alias_slot=%d target_arr=%p alias_arr=%p db=%p "
              "target_offset=%lld alias_offset=%lld",
              stage, startSlot, endSlot, outputIndex, sourceSlot, aliasSlot,
              (void*)array, (void*)outputSlots[aliasSlot], (void*)dataBuffer,
              static_cast<long long>(array->offset()),
              static_cast<long long>(outputSlots[aliasSlot]->offset()));
          ++emittedAliasCount;
        }
      }
    }
    if (aliasCount > emittedAliasCount) {
      DSP_DIAG(
          VERIFY,
          "NNAPI_OUTPUT_TARGET_ALIAS_SUMMARY stage=%s seg[%d-%d] output=%u "
          "source_slot=%d db=%p aliases_total=%d aliases_emitted=%d aliases_omitted=%d",
          stage, startSlot, endSlot, outputIndex, sourceSlot, (void*)dataBuffer,
          aliasCount, emittedAliasCount, aliasCount - emittedAliasCount);
    }
  };

  // Snapshot the CURRENT checkout's values before creating a driver object.
  // Scalar states have no generator. Source-class/policy changes are not
  // reinterpreted as another operand kind or hidden by pointer generations.
  // Staged through the shared kernelspec::RuntimeStateStaging policy
  // (RuntimeStateStaging.h): staging/advance never touch the live generator,
  // and staging.commit() below publishes every staged copy only after this
  // call's device execution and output copyback both succeed.
  std::vector<std::vector<uint8_t>> runtimeInputs;
  runtimeInputs.reserve(compiled->runtimeBindings.size());
  kernelspec::RuntimeStateStaging staging;
  for (size_t memberIndex = 0; memberIndex < compiled->centralMembers.size(); ++memberIndex) {
    const auto& member = compiled->centralMembers[memberIndex];
    if (member.dispatch.runtimeState.empty()) continue;
    const auto& live = slots[member.slotIndex];
    const auto liveIArgs = live.args.runtimeIArgs();
    const auto liveTArgs = live.args.runtimeTArgs();
    const std::string rejection = kernelspec::runtimeStateBindingRejection(member.dispatch, liveIArgs, liveTArgs);
    if (!rejection.empty()) return nnapiFailure(startSlot, endSlot, executionDevice, rejection);
    if (kernelspec::runtimeStateMemberNeedsGenerator(member.dispatch) && live.runtimeRandomGenerator == nullptr)
      return nnapiFailure(startSlot, endSlot, executionDevice, "NNAPI generator operand has no live native producer");
    std::vector<std::vector<uint8_t>> operandBytes =
        staging.bind(member.dispatch, live.runtimeRandomGenerator, liveIArgs, liveTArgs);
    for (auto& bytes : operandBytes) runtimeInputs.push_back(std::move(bytes));
  }
  if (runtimeInputs.size() != compiled->runtimeBindings.size())
    return nnapiFailure(startSlot, endSlot, executionDevice, "NNAPI runtime operand count changed after compilation");

#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
  // Feature level 5 lets the compilation describe the alignment and trailing
  // padding its selected driver expects. Opt in before binding any operands so
  // output lengths may include that padding. Tensor accelerators can otherwise
  // access a full transfer unit past the raw tensor payload.
  const bool usePreferredBufferLayout = apiLevel_ >= 31;
#else
  const bool usePreferredBufferLayout = false;
#endif
  const bool verifyOutputGuards = DSP_DIAG_ENABLED(VERIFY);
  int result = ANEURALNETWORKS_NO_ERROR;

  // Temporary contiguous/cast copies for non-contiguous or dtype-mismatched input arrays
  std::vector<std::unique_ptr<NDArray>> contiguousInputCopies;

  const size_t totalInputCount = compiled->inputMappings.size() + compiled->runtimeBindings.size();
  if (compiled->inputStaging.size() != totalInputCount) {
    compiled->inputStaging.resize(totalInputCount);
  }
  if (compiled->outputStaging.size() != compiled->outputMappings.size()) {
    compiled->outputStaging.resize(compiled->outputMappings.size());
  }

  auto& boundInputPtrs = compiled->scratchBoundInputPtrs;
  auto& boundInputSizes = compiled->scratchBoundInputSizes;
  boundInputPtrs.assign(totalInputCount, nullptr);
  boundInputSizes.assign(totalInputCount, 0);
  bool anyStagingBufferReallocated = false;
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  bool arenaEligible = (apiLevel_ >= 29 && !verifyOutputGuards && compiled->runtimeBindings.empty());
  bool arenaSizeMismatch = false;
  struct DeferredArenaRelease {
    CompiledModel* model = nullptr;
    bool* mismatch = nullptr;
    ~DeferredArenaRelease() {
      if (model != nullptr && mismatch != nullptr && *mismatch && model->sharedArena.valid) {
        model->sharedArena.release();
        model->sharedArena.initAttempted = true;
      }
    }
  } deferredArenaRelease{compiled, &arenaSizeMismatch};
#endif

  // ADR-0145 host-staged index/bound checks (gather/scatter checkIndices
  // whose index is EXTERNAL_INPUT/FROZEN_CONSTANT; DEVICE_PRODUCED declined
  // at admission) run once, centrally, for every backend on every call
  // (checkExternalInputRuntimeGuardsForReplay,
  // NativeDynamicShapePlan_segments.cpp, ahead of every GRAPH_BACKEND
  // executeSegment on both first run and replay -- NNAPI has no
  // capture/replay lane that could skip that point). No per-backend copy
  // here.

  // Stage an input into persistent aligned storage when the driver requires
  // alignment/padding, or keep the live pointer zero-copy when unpadded.
  // Preferred alignment/padding is queried once per compiled segment.
  auto prepareInput = [&](uint32_t idx, int sourceSlot, const void* buffer, size_t bufferSize) -> bool {
    auto& staging = compiled->inputStaging[idx];
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    if (arenaEligible && compiled->sharedArena.valid &&
        idx < compiled->sharedArena.inputOffsets.size()) {
      if (bufferSize == compiled->sharedArena.inputRawBytes[idx]) {
        uint8_t* dst = compiled->sharedArena.mapped + compiled->sharedArena.inputOffsets[idx];
        if (bufferSize > 0) {
          std::memcpy(dst, buffer, bufferSize);
        }
        boundInputPtrs[idx] = dst;
        boundInputSizes[idx] = compiled->sharedArena.inputBoundBytes[idx];
        return true;
      }
      arenaSizeMismatch = true;
    }
#endif
    const size_t rawInputBytes = bufferSize;
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usePreferredBufferLayout) {
      if (!staging.layoutQueried) {
        uint32_t preferredAlignment = 1, preferredPadding = 1;
        result = ANeuralNetworksCompilation_getPreferredMemoryAlignmentForInput(
            compiled->compilation, idx, &preferredAlignment);
        if (result == ANEURALNETWORKS_NO_ERROR)
          result = ANeuralNetworksCompilation_getPreferredMemoryPaddingForInput(
              compiled->compilation, idx, &preferredPadding);
        if (result != ANEURALNETWORKS_NO_ERROR || preferredAlignment == 0 || preferredPadding == 0 ||
            (preferredAlignment & (preferredAlignment - 1)) != 0 ||
            (preferredPadding & (preferredPadding - 1)) != 0) {
          if (result == ANEURALNETWORKS_NO_ERROR) result = ANEURALNETWORKS_BAD_DATA;
          return false;
        }
        staging.alignment = preferredAlignment;
        staging.padding = preferredPadding;
        staging.layoutQueried = true;
      }
      const uint32_t preferredAlignment = staging.alignment;
      const uint32_t preferredPadding = staging.padding;
      const size_t paddingMask = static_cast<size_t>(preferredPadding - 1);
      const size_t alignmentSlack = static_cast<size_t>(preferredAlignment - 1);
      if (bufferSize > std::numeric_limits<size_t>::max() - paddingMask - alignmentSlack) {
        result = ANEURALNETWORKS_BAD_DATA;
        return false;
      }
      if (preferredAlignment > 1 || preferredPadding > 1) {
        const size_t boundBytes = (bufferSize + paddingMask) & ~paddingMask;
        const size_t requiredStorage = alignmentSlack + boundBytes;
        if (staging.storage.size() < requiredStorage || staging.boundBytes != boundBytes) {
          staging.storage.assign(requiredStorage, static_cast<uint8_t>(0));
          const uintptr_t storageAddress = reinterpret_cast<uintptr_t>(staging.storage.data());
          const uintptr_t alignedDataAddress =
              (storageAddress + alignmentSlack) & ~static_cast<uintptr_t>(alignmentSlack);
          staging.dataOffset = static_cast<size_t>(alignedDataAddress - storageAddress);
          staging.rawBytes = bufferSize;
          staging.boundBytes = boundBytes;
          anyStagingBufferReallocated = true;
        } else if (staging.rawBytes != bufferSize) {
          if (boundBytes > bufferSize) {
            std::memset(staging.data() + bufferSize, 0, boundBytes - bufferSize);
          }
          staging.rawBytes = bufferSize;
        }
        if (bufferSize > 0) {
          std::memcpy(staging.data(), buffer, bufferSize);
        }
        DSP_DIAG(EXECUTE, "NNAPI_INPUT_STAGING seg[%d-%d] input=%u source_slot=%d "
                 "raw_bytes=%zu bound_bytes=%zu alignment=%u padding=%u",
                 startSlot, endSlot, idx, sourceSlot, bufferSize, boundBytes, preferredAlignment, preferredPadding);
        buffer = staging.data();
        bufferSize = boundBytes;
      } else {
        staging.rawBytes = rawInputBytes;
      }
    } else {
      staging.rawBytes = rawInputBytes;
    }
#else
    staging.rawBytes = rawInputBytes;
#endif
    boundInputPtrs[idx] = buffer;
    boundInputSizes[idx] = bufferSize;
    return true;
  };

  // Validate and prepare inputs — map source indices to actual NDArray buffers
  for (uint32_t idx = 0; idx < compiled->inputMappings.size(); idx++) {
    auto& mapping = compiled->inputMappings[idx];
    NDArray* arr = nullptr;

    if (mapping.sourceIndex < 0) {
      int extIdx = -(mapping.sourceIndex + 1);
      if (extIdx < numExternalInputs && externalInputs) arr = externalInputs[extIdx];
    } else {
      if (mapping.sourceIndex < totalOutputSlots && outputSlots)
        arr = outputSlots[mapping.sourceIndex];
    }

    if (!arr) {
      DSP_DIAG(EXECUTE, "NnapiGraphBackend: null input array for source %d", mapping.sourceIndex);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI input binding resolved a null array: input=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    DataBuffer* inputDataBuffer = arr->dataBuffer();
    if (inputDataBuffer == nullptr || !inputDataBuffer->isValid()) {
      DSP_DIAG(EXECUTE,
               "NNAPI_INPUT_TARGET_INVALID seg[%d-%d] input=%u source_slot=%d "
               "arr=%p db=%p",
               startSlot, endSlot, idx, mapping.sourceIndex, (void*)arr,
               (void*)inputDataBuffer);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI input target has no valid DataBuffer: input=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }

    if (!matchesCompiledDescriptor(arr, mappingOperand(mapping, mapping.sourceDataType),
                                   mapping.dimensions)) {
      DSP_DIAG(
          EXECUTE,
          "NNAPI_OPERAND_DESCRIPTOR_MISMATCH kind=input seg[%d-%d] input=%u "
          "source_slot=%d expected_dtype=%d actual_dtype=%d expected_rank=%zu "
          "actual_rank=%d",
          startSlot, endSlot, idx, mapping.sourceIndex,
          static_cast<int>(mapping.sourceDataType),
          static_cast<int>(arr->dataType()), mapping.dimensions.size(),
          arr->rankOf());
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI input descriptor differs from the compiled operand: input=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", expectedDtype=" +
              std::to_string(static_cast<int>(mapping.sourceDataType)) +
              ", actualDtype=" + std::to_string(static_cast<int>(arr->dataType())) +
              ", expectedRank=" + std::to_string(mapping.dimensions.size()) +
              ", actualRank=" + std::to_string(arr->rankOf()));
    }

    // Ensure data is on host and contiguous
    arr->syncToHost();

    NDArray* contiguous = arr;
    if (!isDenseCOrder(arr)) {
      auto copy = std::make_unique<NDArray>(arr->dup('c'));
      contiguous = copy.get();
      contiguousInputCopies.push_back(std::move(copy));
    }

    // Bind the representation that addOperand() compiled into the model. A
    // storage view is never converted: its live array's bytes ARE the view's
    // bits (same storage width), so they bind as they are.
    if (!isStorageView(mapping) && contiguous->dataType() != mapping.bindingDataType) {
      auto cast =
          std::make_unique<NDArray>(contiguous->cast(mapping.bindingDataType));
      contiguous = cast.get();
      contiguousInputCopies.push_back(std::move(cast));
    }
    if (!matchesCompiledDescriptor(contiguous, mappingOperand(mapping, mapping.bindingDataType),
                                   mapping.dimensions)) {
      DSP_DIAG(EXECUTE,
               "NNAPI_OPERAND_DESCRIPTOR_MISMATCH kind=bound_input "
               "seg[%d-%d] input=%u source_slot=%d expected_dtype=%d "
               "actual_dtype=%d",
               startSlot, endSlot, idx, mapping.sourceIndex,
               static_cast<int>(mapping.bindingDataType),
               static_cast<int>(contiguous->dataType()));
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI cast input still differs from the compiled operand: input=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", expectedDtype=" +
              std::to_string(static_cast<int>(mapping.bindingDataType)) +
              ", actualDtype=" +
              std::to_string(static_cast<int>(contiguous->dataType())));
    }
    const void* buffer = contiguous->buffer();
    const size_t bufferSize = static_cast<size_t>(contiguous->lengthOf()) * contiguous->sizeOfT();

    if (!prepareInput(idx, mapping.sourceIndex, buffer, bufferSize)) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: input staging failed for idx %d: %s (%d)",
               idx, nnapiStatusName(result), result);
      return nnapiApiFailure(startSlot, endSlot, executionDevice,
                             "ANeuralNetworksExecution_setInput", result);
    }
  }

  for (size_t state = 0; state < runtimeInputs.size(); ++state) {
    const auto& binding = compiled->runtimeBindings[state];
    const auto& bytes = runtimeInputs[state];
    const uint32_t input = static_cast<uint32_t>(compiled->inputMappings.size() + state);
    if (!prepareInput(input, compiled->centralMembers.at(binding.member).slotIndex, bytes.data(), bytes.size())) {
      return nnapiApiFailure(startSlot, endSlot, executionDevice,
                             "ANeuralNetworksExecution_setInput(runtime)", result);
    }
  }

  // Prepare persistent aligned output staging buffers. Preferred alignment and
  // padding are queried once per compiled segment; guard regions are populated
  // and checked when VERIFY diagnostics are active.
  for (uint32_t idx = 0; idx < compiled->outputMappings.size(); idx++) {
    auto& mapping = compiled->outputMappings[idx];
    NDArray* arr = nullptr;

    if (mapping.sourceIndex >= 0 && mapping.sourceIndex < totalOutputSlots && outputSlots) {
      arr = outputSlots[mapping.sourceIndex];
    }

    if (!arr) {
      DSP_DIAG(EXECUTE, "NnapiGraphBackend: null output array for source %d", mapping.sourceIndex);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output binding resolved a null array: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    DataBuffer* outputDataBuffer = arr->dataBuffer();
    if (outputDataBuffer == nullptr || !outputDataBuffer->isValid()) {
      DSP_DIAG(EXECUTE,
               "NNAPI_OUTPUT_TARGET_INVALID seg[%d-%d] output=%u source_slot=%d "
               "stage=before_bind arr=%p db=%p",
               startSlot, endSlot, idx, mapping.sourceIndex, (void*)arr,
               (void*)outputDataBuffer);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output target has no valid DataBuffer before binding: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    recordOutputTargetIdentity("before_bind", idx, mapping.sourceIndex, arr);
    if (!matchesCompiledDescriptor(arr, mappingOperand(mapping, mapping.sourceDataType),
                                   mapping.dimensions)) {
      DSP_DIAG(
          EXECUTE,
          "NNAPI_OPERAND_DESCRIPTOR_MISMATCH kind=output seg[%d-%d] output=%u "
          "source_slot=%d expected_dtype=%d actual_dtype=%d expected_rank=%zu "
          "actual_rank=%d",
          startSlot, endSlot, idx, mapping.sourceIndex,
          static_cast<int>(mapping.sourceDataType),
          static_cast<int>(arr->dataType()), mapping.dimensions.size(),
          arr->rankOf());
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output descriptor differs from the compiled operand: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", expectedDtype=" +
              std::to_string(static_cast<int>(mapping.sourceDataType)) +
              ", actualDtype=" + std::to_string(static_cast<int>(arr->dataType())) +
              ", expectedRank=" + std::to_string(mapping.dimensions.size()) +
              ", actualRank=" + std::to_string(arr->rankOf()));
    }

    auto& staging = compiled->outputStaging[idx];
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usePreferredBufferLayout && !staging.layoutQueried) {
      uint32_t preferredAlignment = 1;
      uint32_t preferredPadding = 1;
      result = ANeuralNetworksCompilation_getPreferredMemoryAlignmentForOutput(
          compiled->compilation, idx, &preferredAlignment);
      if (result == ANEURALNETWORKS_NO_ERROR) {
        result = ANeuralNetworksCompilation_getPreferredMemoryPaddingForOutput(
            compiled->compilation, idx, &preferredPadding);
      }
      if (result != ANEURALNETWORKS_NO_ERROR || preferredAlignment == 0 ||
          (preferredAlignment & (preferredAlignment - 1)) != 0 ||
          preferredPadding == 0 ||
          (preferredPadding & (preferredPadding - 1)) != 0) {
        DSP_DIAG(EXECUTE,
                 "NnapiGraphBackend: invalid preferred output layout for "
                 "output %u: status=%s (%d) alignment=%u padding=%u",
                 idx, nnapiStatusName(result), result,
                 preferredAlignment, preferredPadding);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            "NNAPI preferred output layout is invalid: output=" +
                std::to_string(idx) + ", apiStatus=" +
                nnapiStatusName(result) + " (" + std::to_string(result) +
                "), alignment=" + std::to_string(preferredAlignment) +
                ", padding=" + std::to_string(preferredPadding));
      }
      staging.alignment = preferredAlignment;
      staging.padding = preferredPadding;
      staging.layoutQueried = true;
    }
#endif
    const uint32_t preferredAlignment = staging.alignment;
    const uint32_t preferredPadding = staging.padding;

    const LongType outputLength = arr->lengthOf();
    const size_t elementSize = DataTypeUtils::sizeOf(mapping.bindingDataType);
    const size_t maxBufferBytes = std::numeric_limits<size_t>::max();
    if (outputLength < 0 || elementSize == 0 ||
        static_cast<unsigned long long>(outputLength) >
            static_cast<unsigned long long>(maxBufferBytes / elementSize)) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: invalid staging capacity for output %u "
               "source slot %d length=%lld element_bytes=%zu",
               idx, mapping.sourceIndex, static_cast<long long>(outputLength),
               elementSize);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output staging capacity is invalid: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", length=" +
              std::to_string(outputLength) + ", elementBytes=" +
              std::to_string(elementSize));
    }

    const size_t rawBytes = static_cast<size_t>(outputLength) * elementSize;
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    if (arenaEligible && !arenaSizeMismatch && compiled->sharedArena.valid &&
        idx < compiled->sharedArena.outputOffsets.size()) {
      if (rawBytes == compiled->sharedArena.outputRawBytes[idx]) {
        continue;
      }
      arenaSizeMismatch = true;
    }
#endif
    const size_t paddingMask = static_cast<size_t>(preferredPadding - 1);
    const size_t alignmentSlack = static_cast<size_t>(preferredAlignment - 1);
    if (rawBytes > maxBufferBytes - paddingMask) {
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output padded-size overflow: output=" +
              std::to_string(idx) + ", rawBytes=" +
              std::to_string(rawBytes) + ", padding=" +
              std::to_string(preferredPadding));
    }
    const size_t boundBytes = (rawBytes + paddingMask) & ~paddingMask;
    const size_t guardBytes = verifyOutputGuards ? (2 * kNnapiOutputGuardBytes) : 0;
    if (alignmentSlack > maxBufferBytes - guardBytes ||
        boundBytes > maxBufferBytes - guardBytes - alignmentSlack) {
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output guarded staging-size overflow: output=" +
              std::to_string(idx) + ", boundBytes=" +
              std::to_string(boundBytes) + ", alignment=" +
              std::to_string(preferredAlignment) + ", guardBytes=" +
              std::to_string(guardBytes));
    }

    const size_t requiredStorage = guardBytes + alignmentSlack + boundBytes;
    if (staging.storage.size() < requiredStorage ||
        staging.boundBytes != boundBytes ||
        staging.rawBytes != rawBytes ||
        staging.guarded != verifyOutputGuards) {
      staging.storage.assign(requiredStorage,
                             verifyOutputGuards ? kNnapiOutputGuardValue : static_cast<uint8_t>(0));
      const uintptr_t storageAddress =
          reinterpret_cast<uintptr_t>(staging.storage.data());
      const uintptr_t minimumDataAddress =
          storageAddress + (verifyOutputGuards ? kNnapiOutputGuardBytes : 0);
      const uintptr_t alignedDataAddress =
          (minimumDataAddress + alignmentSlack) & ~static_cast<uintptr_t>(alignmentSlack);
      staging.dataOffset = static_cast<size_t>(alignedDataAddress - storageAddress);
      staging.rawBytes = rawBytes;
      staging.boundBytes = boundBytes;
      staging.guarded = verifyOutputGuards;
      if (verifyOutputGuards && boundBytes > 0) {
        std::memset(staging.data(), 0, boundBytes);
      }
      anyStagingBufferReallocated = true;
    }

    DSP_DIAG(
        EXECUTE,
        "NNAPI_OUTPUT_STAGING seg[%d-%d] output=%u source_slot=%d "
        "source_dtype=%d binding_dtype=%d storage_bytes=%zu raw_bytes=%zu "
        "bound_bytes=%zu alignment=%u padding=%u",
        startSlot, endSlot, idx, mapping.sourceIndex,
        static_cast<int>(mapping.sourceDataType),
        static_cast<int>(mapping.bindingDataType),
        arr->lengthOf() * arr->sizeOfT(), rawBytes, boundBytes,
        preferredAlignment, preferredPadding);
  }

  // Lazily create a burst object (API 29+) for FMQ fast-path execution.
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (apiLevel_ >= 29 && !compiled->burstInitAttempted) {
    compiled->burstInitAttempted = true;
    ANeuralNetworksBurst* newBurst = nullptr;
    const int burstStatus = ANeuralNetworksBurst_create(compiled->compilation, &newBurst);
    if (burstStatus == ANEURALNETWORKS_NO_ERROR && newBurst != nullptr) {
      compiled->burst = newBurst;
      DSP_DIAG(EXECUTE, "NNAPI_BURST_CREATED seg[%d-%d]", startSlot, endSlot);
    } else {
      DSP_DIAG(EXECUTE, "NNAPI_BURST_UNAVAILABLE seg[%d-%d] status=%s (%d)",
               startSlot, endSlot, nnapiStatusName(burstStatus), burstStatus);
    }
  }
#endif

  // Lazily create a single ashmem + ANeuralNetworksMemory arena (API 29+) so
  // ANeuralNetworksBurst caches the memory handle inside the EdgeTPU HAL across
  // calls instead of copying raw host pointers through temporary ashmem every step.
  bool usingSharedArena = false;
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (arenaSizeMismatch) {
    arenaEligible = false;
    anyStagingBufferReallocated = true;
  }
  if (arenaEligible && !compiled->sharedArena.initAttempted) {
    compiled->sharedArena.initAttempted = true;
    const size_t outCount = compiled->outputMappings.size();
    bool sizesOk = (totalInputCount + outCount) > 0;
    size_t offset = 0;
    std::vector<size_t> inOffsets(totalInputCount, 0);
    std::vector<size_t> inRaw(totalInputCount, 0);
    std::vector<size_t> inBound(totalInputCount, 0);
    std::vector<size_t> outOffsets(outCount, 0);
    std::vector<size_t> outRaw(outCount, 0);
    std::vector<size_t> outBound(outCount, 0);
    constexpr size_t kMaxSharedArenaBytes = 256ULL * 1024ULL * 1024ULL;
    for (size_t i = 0; i < totalInputCount && sizesOk; ++i) {
      const size_t bound = boundInputSizes[i];
      if (bound == 0 || boundInputPtrs[i] == nullptr) {
        sizesOk = false;
        break;
      }
      const size_t align = std::max<size_t>(64, compiled->inputStaging[i].alignment);
      offset = (offset + align - 1) & ~(align - 1);
      if (bound > kMaxSharedArenaBytes || offset > kMaxSharedArenaBytes - bound) {
        sizesOk = false;
        break;
      }
      inOffsets[i] = offset;
      inRaw[i] = compiled->inputStaging[i].rawBytes;
      inBound[i] = bound;
      offset += bound;
    }
    for (size_t i = 0; i < outCount && sizesOk; ++i) {
      const size_t bound = compiled->outputStaging[i].boundBytes;
      if (bound == 0) {
        sizesOk = false;
        break;
      }
      const size_t align = std::max<size_t>(64, compiled->outputStaging[i].alignment);
      offset = (offset + align - 1) & ~(align - 1);
      if (bound > kMaxSharedArenaBytes || offset > kMaxSharedArenaBytes - bound) {
        sizesOk = false;
        break;
      }
      outOffsets[i] = offset;
      outRaw[i] = compiled->outputStaging[i].rawBytes;
      outBound[i] = bound;
      offset += bound;
    }
    if (sizesOk && offset > 0) {
      const size_t pageBytes = std::max<size_t>(4096, (offset + 4095) & ~size_t(4095));
      int fd = createAndroidSharedMemoryFd("nd4j_nnapi_seg", pageBytes);
      if (fd >= 0) {
        void* mapped = mmap(nullptr, pageBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapped != nullptr && mapped != MAP_FAILED) {
          ANeuralNetworksMemory* mem = nullptr;
          const int memStatus = ANeuralNetworksMemory_createFromFd(
              pageBytes, PROT_READ | PROT_WRITE, fd, 0, &mem);
          if (memStatus == ANEURALNETWORKS_NO_ERROR && mem != nullptr) {
            auto& arena = compiled->sharedArena;
            arena.fd = fd;
            arena.mapped = static_cast<uint8_t*>(mapped);
            arena.totalBytes = pageBytes;
            arena.memory = mem;
            arena.inputOffsets = std::move(inOffsets);
            arena.inputRawBytes = std::move(inRaw);
            arena.inputBoundBytes = std::move(inBound);
            arena.outputOffsets = std::move(outOffsets);
            arena.outputRawBytes = std::move(outRaw);
            arena.outputBoundBytes = std::move(outBound);
            for (size_t i = 0; i < totalInputCount; ++i) {
              std::memcpy(arena.mapped + arena.inputOffsets[i],
                          boundInputPtrs[i], arena.inputBoundBytes[i]);
            }
            arena.valid = true;
            anyStagingBufferReallocated = true;
            DSP_DIAG(EXECUTE,
                     "NNAPI_SHARED_ARENA_CREATED seg[%d-%d] bytes=%zu inputs=%zu outputs=%zu",
                     startSlot, endSlot, pageBytes, totalInputCount, outCount);
          } else {
            munmap(mapped, pageBytes);
            close(fd);
            DSP_DIAG(EXECUTE,
                     "NNAPI_SHARED_ARENA_UNAVAILABLE seg[%d-%d] status=%s (%d)",
                     startSlot, endSlot, nnapiStatusName(memStatus), memStatus);
          }
        } else {
          close(fd);
        }
      }
    }
  }
  usingSharedArena = arenaEligible && compiled->sharedArena.valid;
#endif

  // Driver ownership for one-shot fallback executions.
  struct ExecutionOwner {
    ANeuralNetworksExecution* value = nullptr;
    void release() {
      if (value != nullptr) ANeuralNetworksExecution_free(value);
      value = nullptr;
    }
    ~ExecutionOwner() { release(); }
  } ownedExecution;

  auto bindAllOperands = [&](ANeuralNetworksExecution* exec) -> bool {
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    if (usingSharedArena) {
      const auto& arena = compiled->sharedArena;
      for (uint32_t idx = 0; idx < totalInputCount; ++idx) {
        result = ANeuralNetworksExecution_setInputFromMemory(
            exec, idx, nullptr, arena.memory,
            arena.inputOffsets[idx], arena.inputBoundBytes[idx]);
        if (result != ANEURALNETWORKS_NO_ERROR) {
          DSP_DIAG(EXECUTE, "NnapiGraphBackend: setInputFromMemory failed for idx %u: %s (%d)",
                   idx, nnapiStatusName(result), result);
          return false;
        }
      }
      for (uint32_t idx = 0; idx < compiled->outputMappings.size(); ++idx) {
        result = ANeuralNetworksExecution_setOutputFromMemory(
            exec, idx, nullptr, arena.memory,
            arena.outputOffsets[idx], arena.outputBoundBytes[idx]);
        if (result != ANEURALNETWORKS_NO_ERROR) {
          DSP_DIAG(EXECUTE, "NnapiGraphBackend: setOutputFromMemory failed for idx %u: %s (%d)",
                   idx, nnapiStatusName(result), result);
          return false;
        }
      }
      return true;
    }
#endif
    for (uint32_t idx = 0; idx < totalInputCount; ++idx) {
      result = ANeuralNetworksExecution_setInput(
          exec, idx, nullptr, boundInputPtrs[idx], boundInputSizes[idx]);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(EXECUTE, "NnapiGraphBackend: setInput failed for idx %u: %s (%d)",
                 idx, nnapiStatusName(result), result);
        return false;
      }
    }
    for (uint32_t idx = 0; idx < compiled->outputMappings.size(); ++idx) {
      auto& outStaging = compiled->outputStaging[idx];
      result = ANeuralNetworksExecution_setOutput(
          exec, idx, nullptr, outStaging.data(), outStaging.boundBytes);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(EXECUTE, "NnapiGraphBackend: setOutput failed for idx %u: %s (%d)",
                 idx, nnapiStatusName(result), result);
        return false;
      }
    }
    return true;
  };

  ANeuralNetworksExecution* activeExecution = nullptr;
  bool usingReusableExecution = false;

#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
  const bool canUseReusable =
      usePreferredBufferLayout &&
      compiled->runtimeBindings.empty() &&
      !compiled->reusableExecutionDisabled &&
      (usingSharedArena || contiguousInputCopies.empty());
  if (canUseReusable) {
    if (compiled->reusableExecution != nullptr &&
        (anyStagingBufferReallocated ||
         (!usingSharedArena &&
          (compiled->reusableBoundInputPtrs != boundInputPtrs ||
           compiled->reusableBoundInputSizes != boundInputSizes)))) {
      ANeuralNetworksExecution_free(compiled->reusableExecution);
      compiled->reusableExecution = nullptr;
    }
    if (compiled->reusableExecution == nullptr) {
      ANeuralNetworksExecution* reusable = nullptr;
      result = ANeuralNetworksExecution_create(compiled->compilation, &reusable);
      if (result == ANEURALNETWORKS_NO_ERROR && reusable != nullptr) {
        result = ANeuralNetworksExecution_enableInputAndOutputPadding(reusable, true);
        if (result == ANEURALNETWORKS_NO_ERROR) {
          result = ANeuralNetworksExecution_setReusable(reusable, true);
        }
        if (result == ANEURALNETWORKS_NO_ERROR && bindAllOperands(reusable)) {
          compiled->reusableExecution = reusable;
          compiled->reusableBoundInputPtrs = boundInputPtrs;
          compiled->reusableBoundInputSizes = boundInputSizes;
          DSP_DIAG(EXECUTE, "NNAPI_REUSABLE_EXECUTION_BOUND seg[%d-%d] shared_arena=%d",
                   startSlot, endSlot, usingSharedArena ? 1 : 0);
        } else {
          ANeuralNetworksExecution_free(reusable);
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
          if (usingSharedArena) {
            compiled->sharedArena.release();
            compiled->sharedArena.initAttempted = true;
            usingSharedArena = false;
            DSP_DIAG(EXECUTE,
                     "NNAPI_SHARED_ARENA_FALLBACK seg[%d-%d] status=%s (%d)",
                     startSlot, endSlot, nnapiStatusName(result), result);
          } else
#endif
          {
            compiled->reusableExecutionDisabled = true;
            DSP_DIAG(EXECUTE, "NNAPI_REUSABLE_EXECUTION_DISABLED seg[%d-%d] status=%s (%d)",
                     startSlot, endSlot, nnapiStatusName(result), result);
          }
        }
      }
    }
    if (compiled->reusableExecution != nullptr) {
      activeExecution = compiled->reusableExecution;
      usingReusableExecution = true;
    }
  }
#endif

  if (activeExecution == nullptr) {
    ANeuralNetworksExecution*& execution = ownedExecution.value;
    result = ANeuralNetworksExecution_create(compiled->compilation, &execution);
    if (result != ANEURALNETWORKS_NO_ERROR || !execution) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: failed to create execution: %s (%d)",
               nnapiStatusName(result), result);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        return nnapiApiFailure(startSlot, endSlot, executionDevice,
                               "ANeuralNetworksExecution_create", result);
      }
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "ANeuralNetworksExecution_create returned ANEURALNETWORKS_NO_ERROR (0) but produced a null execution");
    }
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usePreferredBufferLayout) {
      result = ANeuralNetworksExecution_enableInputAndOutputPadding(execution, true);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(EXECUTE,
                 "NnapiGraphBackend: failed to enable NNAPI operand padding: %s (%d)",
                 nnapiStatusName(result), result);
        ownedExecution.release();
        return nnapiApiFailure(
            startSlot, endSlot, executionDevice,
            "ANeuralNetworksExecution_enableInputAndOutputPadding", result);
      }
    }
#endif
    if (!bindAllOperands(execution)) {
      ownedExecution.release();
      return nnapiApiFailure(startSlot, endSlot, executionDevice,
                             "ANeuralNetworksExecution_setInput/setOutput", result);
    }
    activeExecution = execution;
  }

  // Execute synchronously via burstCompute (FMQ fast path, API 29+), falling
  // back to synchronous compute (API 29+) or startCompute + wait (API < 29).
  DSP_DIAG(EXECUTE,
           "NNAPI_DEVICE_EXECUTE_BEGIN device=%s seg[%d-%d]",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           startSlot, endSlot);
  DSP_DIAG(EXECUTE, "NNAPI_PHASE start_compute_begin seg[%d-%d]", startSlot, endSlot);
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (compiled->burst != nullptr) {
    result = ANeuralNetworksExecution_burstCompute(activeExecution, compiled->burst);
  } else if (apiLevel_ >= 29) {
    result = ANeuralNetworksExecution_compute(activeExecution);
  } else {
    ANeuralNetworksEvent* event = nullptr;
    result = ANeuralNetworksExecution_startCompute(activeExecution, &event);
    if (result == ANEURALNETWORKS_NO_ERROR) {
      result = ANeuralNetworksEvent_wait(event);
      ANeuralNetworksEvent_free(event);
    }
  }
#else
  {
    ANeuralNetworksEvent* event = nullptr;
    result = ANeuralNetworksExecution_startCompute(activeExecution, &event);
    if (result == ANEURALNETWORKS_NO_ERROR) {
      DSP_DIAG(EXECUTE, "NNAPI_PHASE event_wait_begin seg[%d-%d]", startSlot, endSlot);
      result = ANeuralNetworksEvent_wait(event);
      DSP_DIAG(EXECUTE,
               "NNAPI_PHASE event_wait_done seg[%d-%d] status=%s (%d)",
               startSlot, endSlot, nnapiStatusName(result), result);
      ANeuralNetworksEvent_free(event);
    }
  }
#endif
  ownedExecution.release();

  if (result != ANEURALNETWORKS_NO_ERROR) {
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usingReusableExecution && compiled->reusableExecution != nullptr) {
      ANeuralNetworksExecution_free(compiled->reusableExecution);
      compiled->reusableExecution = nullptr;
    }
#endif
    DSP_DIAG(EXECUTE,
             "NnapiGraphBackend: execution failed for segment [%d-%d]: %s (%d)",
             startSlot, endSlot, nnapiStatusName(result), result);
    return nnapiApiFailure(startSlot, endSlot, executionDevice,
                           "ANeuralNetworksExecution_compute", result);
  }

  // Publish accelerator outputs only after compute completed. Staging data
  // is copied directly into contiguous C-order targets (zero NDArray allocation),
  // falling back to NDArray::assign only for strided or dtype-converting targets.
  for (uint32_t idx = 0; idx < compiled->outputMappings.size(); idx++) {
    auto& mapping = compiled->outputMappings[idx];
    if (mapping.sourceIndex < 0 || mapping.sourceIndex >= totalOutputSlots || !outputSlots) {
      continue;
    }

    NDArray* arr = outputSlots[mapping.sourceIndex];
    if (!arr) {
      continue;
    }
    DataBuffer* outputDataBuffer = arr->dataBuffer();
    if (outputDataBuffer == nullptr || !outputDataBuffer->isValid()) {
      DSP_DIAG(EXECUTE,
               "NNAPI_OUTPUT_TARGET_INVALID seg[%d-%d] output=%u source_slot=%d "
               "stage=before_copyback arr=%p db=%p",
               startSlot, endSlot, idx, mapping.sourceIndex, (void*)arr,
               (void*)outputDataBuffer);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output target became invalid before copyback: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    recordOutputTargetIdentity("before_copyback", idx, mapping.sourceIndex, arr);

    auto& outStaging = compiled->outputStaging[idx];
    if (!usingSharedArena && outStaging.guarded) {
      const bool prefixGuardIntact = std::all_of(
          outStaging.storage.begin(), outStaging.storage.begin() + outStaging.dataOffset,
          [](uint8_t value) { return value == kNnapiOutputGuardValue; });
      const bool suffixGuardIntact = std::all_of(
          outStaging.storage.begin() + outStaging.dataOffset + outStaging.boundBytes,
          outStaging.storage.end(),
          [](uint8_t value) { return value == kNnapiOutputGuardValue; });
      if (!prefixGuardIntact || !suffixGuardIntact) {
        DSP_DIAG(EXECUTE,
                 "NNAPI_OUTPUT_GUARD_CORRUPTION seg[%d-%d] output=%u "
                 "source_slot=%d raw_bytes=%zu bound_bytes=%zu alignment=%u "
                 "padding=%u prefix_intact=%d suffix_intact=%d",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 outStaging.rawBytes, outStaging.boundBytes, outStaging.alignment,
                 outStaging.padding, prefixGuardIntact ? 1 : 0,
                 suffixGuardIntact ? 1 : 0);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            "NNAPI driver wrote outside the bound output buffer: output=" +
                std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", rawBytes=" +
                std::to_string(outStaging.rawBytes) + ", boundBytes=" +
                std::to_string(outStaging.boundBytes) + ", prefixGuardIntact=" +
                std::to_string(prefixGuardIntact ? 1 : 0) +
                ", suffixGuardIntact=" +
                std::to_string(suffixGuardIntact ? 1 : 0));
      }
    }

    // Shape-only warmup publishes metadata-only placeholders (primary == nullptr).
    // Materialize backing storage in-place before copyback so wrapper/DataBuffer
    // identity survives for downstream views and aliases (matching AclGraphBackend).
    if (!arr->isEmpty() && outputDataBuffer->primary() == nullptr &&
        !arr->isView() && arr->offset() == 0) {
      outputDataBuffer->allocatePrimary();
    }
    if (!arr->isEmpty() && outputDataBuffer->primary() == nullptr) {
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output target has no primary storage before copyback: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    uint8_t* outputDataPtr = outStaging.data();
    size_t outputRawBytes = outStaging.rawBytes;
#if defined(__ANDROID__) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
    if (usingSharedArena) {
      outputDataPtr = compiled->sharedArena.mapped + compiled->sharedArena.outputOffsets[idx];
      outputRawBytes = compiled->sharedArena.outputRawBytes[idx];
    }
#endif
    if (!arr->isEmpty() && outputRawBytes > 0) {
      const DataType effectiveStagingType =
          isStorageView(mapping) ? arr->dataType() : mapping.bindingDataType;
      if (arr->dataType() == effectiveStagingType && isDenseCOrder(arr)) {
        std::memcpy(arr->buffer(), outputDataPtr, outputRawBytes);
      } else {
        std::vector<LongType> stagingShape = mapping.dimensions;
        NDArray boundOutput(outputDataPtr, 'c', stagingShape,
                            effectiveStagingType, arr->getContext(), false);
        boundOutput.tickWriteHost();
        arr->assign(&boundOutput);
      }
    }
    if (!outputDataBuffer->isValid()) {
      DSP_DIAG(EXECUTE,
               "NNAPI_OUTPUT_TARGET_INVALID seg[%d-%d] output=%u source_slot=%d "
               "stage=after_copyback arr=%p db=%p",
               startSlot, endSlot, idx, mapping.sourceIndex, (void*)arr,
               (void*)outputDataBuffer);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output target became invalid after copyback: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    recordOutputTargetIdentity("after_copyback", idx, mapping.sourceIndex, arr);
    DSP_DIAG(EXECUTE,
             "NNAPI_OUTPUT_COPYBACK seg[%d-%d] output=%u source_slot=%d "
             "source_dtype=%d binding_dtype=%d",
             startSlot, endSlot, idx, mapping.sourceIndex,
             static_cast<int>(mapping.sourceDataType),
             static_cast<int>(mapping.bindingDataType));
    arr->tickWriteHost();
  }

  staging.commit();
  // Successful device execution alone is insufficient: every requested
  // framework output has now survived staging, range checks and publication.
  if (compiled->executedSuccessfully) compiled->publish(kernelspec::CentralLaneEvidenceStage::CACHE_REUSED);
  compiled->publish(kernelspec::CentralLaneEvidenceStage::EXECUTED);
  compiled->executedSuccessfully = true;
  DSP_DIAG(EXECUTE,
           "NNAPI_DEVICE_EXECUTE_DONE device=%s seg[%d-%d] status=%s (0)",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           startSlot, endSlot, nnapiStatusName(ANEURALNETWORKS_NO_ERROR));
  DSP_DIAG(EXECUTE, "NNAPI_PHASE execute_done seg[%d-%d]", startSlot, endSlot);
  return Status::OK;
}

// ─── Cache management ───────────────────────────────────────────────────────

void NnapiGraphBackend::invalidateCache() { compiledArtifacts_.invalidateAll(); }

std::vector<CompilationAuditEntry> NnapiGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_.get();
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_NNAPI
