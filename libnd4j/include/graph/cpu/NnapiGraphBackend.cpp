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

#include <graph/cpu/NnapiGraphBackend.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/ReplayCacheManager.h>
#include <graph/gpu/OpCategoryTable.h>
#include <execution/LaunchContext.h>
#include <helpers/logger.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/per_token_quant.h>
#include <system/Environment.h>
#include <types/float16.h>

#include <android/NeuralNetworks.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <iomanip>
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

// Resolve only actual DECLARE_SYN spellings. Arbitrary case folding merges
// distinct contracts, notably scalar pow and binary Pow.
static std::string nnapiOpKey(const std::string& name) {
  if (name == "Sub" || name == "sub") return "subtract";
  if (name == "Mul") return "multiply";
  if (name == "Div") return "divide";
  if (name == "RealDiv") return "realdiv";
  if (name == "AvgPool" || name == "AvgPool2D" || name == "avgpool") return "avgpool2d";
  if (name == "MaxPool" || name == "MaxPool2D" || name == "maxpool") return "maxpool2d";
  if (name == "ParallelConcat") return "concat";
  if (name == "Floor") return "floor";
  if (name == "Cast") return "cast";
  return name;
}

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

static bool isDenseCOrder(NDArray* arr) {
  return arr != nullptr && arr->ordering() == 'c' &&
         shape::strideDescendingCAscendingF(arr->shapeInfo());
}

static bool derivePlanSymmetricInt8Scale(NDArray* array,
                                         float& absoluteMaximum,
                                         float& scale,
                                         std::string& reason) {
  if (array == nullptr || array->isEmpty() ||
      !DataTypeUtils::isR(array->dataType())) {
    reason = "plan calibration requires a non-empty floating-point tensor";
    return false;
  }
  array->syncToHost();
  std::unique_ptr<NDArray> reduced(array->reduceNumber(reduce::AMax));
  if (!reduced) {
    reason = "plan calibration failed to compute absolute maximum";
    return false;
  }
  absoluteMaximum = reduced->e<float>(0);
  if (!std::isfinite(absoluteMaximum) || absoluteMaximum < 0.0f) {
    reason = "plan calibration produced a non-finite absolute maximum";
    return false;
  }
  scale = sd::ops::helpers::symmetricInt8ScaleFromAbsMax(absoluteMaximum);
  if (!std::isfinite(scale) || scale <= 0.0f) {
    reason = "plan calibration produced an invalid symmetric INT8 scale";
    return false;
  }
  return true;
}

// A single value warmup must not make a direct EdgeTPU artifact depend on the
// exact last bit of that sample's extrema. Fixed-generation plans execute the
// same immutable artifact across many tokens, and transformer residuals can
// legitimately move a little beyond the first observed range. Expand external
// quantized boundaries by 100%, then round to a power-of-two bucket. Production
// Qwen traces show token-to-token extrema up to roughly 2x the BOS-only warmup
// range. The guard absorbs that recurrent drift, while bucketing keeps the artifact/cache
// identity stable for equivalent warmups. Values outside the bucket still fail
// closed in executeSegmentImpl rather than being silently clipped.
static constexpr double kCompiledBoundaryCalibrationHeadroom = 2.0;
// Q4 output publication cannot inspect the pre-quantized accelerator result.
// Keep the positive INT8 endpoint outside the admitted calibration interval so
// code 127 remains an unambiguous device-side overflow sentinel. Code 126 is
// the largest representation of a value still inside the frozen envelope.
static constexpr float kCompiledQ4OutputInteriorQuantMax = 126.0f;

static bool deriveGuardedCalibrationBucket(
    float observedAbsoluteMaximum, float observedScale,
    float& admittedAbsoluteMaximum, float& scale, std::string& reason,
    double headroom = kCompiledBoundaryCalibrationHeadroom) {
  if (!std::isfinite(observedAbsoluteMaximum) ||
      observedAbsoluteMaximum <= 0.0f) {
    // The shared symmetric quantizer intentionally uses scale=1 for an all-zero
    // tensor. That is appropriate for eager quantization, but it is not a valid
    // predictor for a long-lived compiled boundary: admitting +/-127 from a
    // zero-only sample would silently quantize later small values to zero.
    reason = "signed pointwise calibration requires a positive observed range";
    return false;
  }

  const double guarded = std::max(
      static_cast<double>(observedAbsoluteMaximum) * headroom,
      static_cast<double>(observedScale) *
          sd::ops::helpers::SYMMETRIC_INT8_QUANT_MAX);
  int exponent = 0;
  const double fraction = std::frexp(guarded, &exponent);
  const double bucket = fraction == 0.5
                            ? std::ldexp(1.0, exponent - 1)
                            : std::ldexp(1.0, exponent);
  if (!std::isfinite(bucket) || bucket <= 0.0 ||
      bucket > static_cast<double>(std::numeric_limits<float>::max())) {
    reason = "signed pointwise calibration bucket is invalid";
    return false;
  }

  admittedAbsoluteMaximum = static_cast<float>(bucket);
  scale = sd::ops::helpers::symmetricInt8ScaleFromAbsMax(
      admittedAbsoluteMaximum);
  if (!std::isfinite(scale) || scale <= 0.0f) {
    reason = "signed pointwise calibration bucket produced an invalid scale";
    return false;
  }
  return true;
}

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
static constexpr const char* kTensorG3Q4CalibrationMetadataAbi =
    "sdx.nnapi.q4.calibration.v1";
static constexpr const char* kTensorG3SignedPointwiseLoweringAbi =
    "nnapi-edgetpu-signed-pointwise-v7-dynamic-boundary-safe";
static constexpr const char* kDirectNnapiLoweringAbi =
    "nnapi-direct-v1";

struct StableDigest256 {
  std::array<uint64_t, 4> lanes = {
      1469598103934665603ULL,
      1469598103934665603ULL ^ 0x9e3779b97f4a7c15ULL,
      1469598103934665603ULL ^ 0xc2b2ae3d27d4eb4fULL,
      1469598103934665603ULL ^ 0x165667b19e3779f9ULL};

  void mix(const void* data, size_t bytes) {
    const auto* values = static_cast<const uint8_t*>(data);
    for (size_t index = 0; index < bytes; ++index) {
      for (size_t lane = 0; lane < lanes.size(); ++lane) {
        lanes[lane] ^= static_cast<uint64_t>(values[index]) +
                       static_cast<uint64_t>(lane * 0x31U);
        lanes[lane] *= 1099511628211ULL + static_cast<uint64_t>(lane * 2U);
      }
    }
  }

  template <typename T>
  void mixValue(const T& value) {
    mix(&value, sizeof(value));
  }

  void mixString(const std::string& value) {
    mix(value.data(), value.size());
    const uint8_t terminator = 0xff;
    mix(&terminator, 1);
  }

  std::array<uint8_t, kNnapiCacheTokenBytes> bytes() const {
    std::array<uint8_t, kNnapiCacheTokenBytes> result{};
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
      for (size_t byte = 0; byte < sizeof(uint64_t); ++byte) {
        result[lane * sizeof(uint64_t) + byte] =
            static_cast<uint8_t>((lanes[lane] >> (byte * 8)) & 0xffU);
      }
    }
    return result;
  }

  std::string hex() const {
    const auto digestBytes = bytes();
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (uint8_t value : digestBytes) {
      output << std::setw(2) << static_cast<unsigned int>(value);
    }
    return output.str();
  }
};

static void mixNnapiCacheToken(
    std::array<uint8_t, kNnapiCacheTokenBytes>& token,
    const std::string& loweringIdentity) {
  StableDigest256 digest;
  digest.mix(token.data(), token.size());
  digest.mixString(loweringIdentity);
  token = digest.bytes();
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
  StableDigest256 digest;
  digest.mixString("nnapi-requested-outputs-v1");
  const int outputCount = static_cast<int>(outputs.size());
  digest.mixValue(outputCount);
  for (int output : outputs) digest.mixValue(output);
  return digest.hex();
}

static bool isQ4KQMatMul(const NativeSlot& slot) {
  return nnapiOpKey(slot.ident.opName) == "ggml_qmatmul" &&
         slot.args.numIArgs == 4 && slot.args.iArgs != nullptr &&
         slot.args.iArgs[0] == 8;
}

struct FinalizedQ4KCalibration {
  int sampleCount = 0;
  std::string datasetSha256;
  float activationScale = 0.0f;
  float outputScale = 0.0f;
};

static bool isLowercaseSha256(const std::string& value) {
  if (value.size() != 64) return false;
  for (char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

static bool parsePositiveFloat(const std::string& value, float& result) {
  errno = 0;
  char* end = nullptr;
  result = std::strtof(value.c_str(), &end);
  return errno == 0 && end != value.c_str() && end != nullptr && *end == '\0' &&
         std::isfinite(result) && result > 0.0f;
}

static bool parseFinalizedQ4KCalibration(
    const NativeSlot& slot, FinalizedQ4KCalibration& calibration,
    std::string& reason) {
  if (slot.args.numSArgs != 5 || slot.args.sArgs == nullptr) {
    reason = "Q4_K requires five finalized calibration string arguments";
    return false;
  }
  if (slot.args.sArgs[0] != kTensorG3Q4CalibrationMetadataAbi) {
    reason = "Q4_K calibration metadata ABI is missing or unsupported";
    return false;
  }
  errno = 0;
  char* sampleEnd = nullptr;
  const long samples = std::strtol(
      slot.args.sArgs[1].c_str(), &sampleEnd, 10);
  if (errno != 0 || sampleEnd == slot.args.sArgs[1].c_str() ||
      sampleEnd == nullptr || *sampleEnd != '\0' || samples < 32 ||
      samples > std::numeric_limits<int>::max()) {
    reason = "Q4_K calibration sample count must be an integer of at least 32";
    return false;
  }
  if (!isLowercaseSha256(slot.args.sArgs[2])) {
    reason = "Q4_K calibration dataset digest must be lowercase SHA-256";
    return false;
  }
  float activationScale = 0.0f;
  float outputScale = 0.0f;
  if (!parsePositiveFloat(slot.args.sArgs[3], activationScale) ||
      !parsePositiveFloat(slot.args.sArgs[4], outputScale)) {
    reason = "Q4_K finalized activation/output scales must be finite and positive";
    return false;
  }
  const float activationEnvelope =
      activationScale * sd::ops::helpers::SYMMETRIC_INT8_QUANT_MAX;
  const float outputEnvelope = outputScale * kCompiledQ4OutputInteriorQuantMax;
  if (!std::isfinite(activationEnvelope) || activationEnvelope <= 0.0f ||
      !std::isfinite(outputEnvelope) || outputEnvelope <= 0.0f) {
    reason = "Q4_K finalized calibration scales overflow their INT8 envelopes";
    return false;
  }
  calibration.sampleCount = static_cast<int>(samples);
  calibration.datasetSha256 = slot.args.sArgs[2];
  calibration.activationScale = activationScale;
  calibration.outputScale = outputScale;
  return true;
}

static NDArray* resolveNnapiSourceArray(
    int sourceIndex, NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots) {
  if (sourceIndex < 0) {
    const int externalIndex = -(sourceIndex + 1);
    return externalIndex >= 0 && externalIndex < numExternalInputs &&
                   externalInputs != nullptr
               ? externalInputs[externalIndex]
               : nullptr;
  }
  return sourceIndex < totalOutputSlots && outputSlots != nullptr
             ? outputSlots[sourceIndex]
             : nullptr;
}

static bool isSignedPointwiseOpName(const std::string& opName) {
  const std::string name = nnapiOpKey(opName);
  return name == "add" || name == "multiply" ||
         name == "sigmoid";
}

static bool isEdgeTpuSignedPointwiseSlot(const NativeSlot& slot) {
  if (!isSignedPointwiseOpName(slot.ident.opName)) return false;
  const std::string name = nnapiOpKey(slot.ident.opName);
  const bool multiply = name == "multiply";
  // Squaring feeds RMS/L2 normalization reductions. Quantizing those tiny
  // squared values to INT8 destroys the norm and amplifies the following
  // divide by orders of magnitude, so normalization squares remain on the
  // floating ARM path.
  if (multiply && slot.wiring.numInputs == 2 &&
      slot.wiring.inputSourceIndices != nullptr &&
      slot.wiring.inputSourceIndices[0] == slot.wiring.inputSourceIndices[1]) {
    return false;
  }
  return true;
}

static bool isSignedPointwiseSegment(NativeSlot* slots, int startSlot,
                                     int endSlot) {
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot) return false;
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    if (!isEdgeTpuSignedPointwiseSlot(slots[slotIndex])) return false;
  }
  return true;
}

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

static bool isRmsNormalizationOutputSource(NativeSlot* slots,
                                           int endExclusive,
                                           int sourceIndex) {
  const int divideSlot = findProducerSlot(slots, endExclusive, sourceIndex);
  if (divideSlot < 0 || nnapiOpKey(slots[divideSlot].ident.opName) != "divide" ||
      slots[divideSlot].wiring.numInputs != 2 ||
      slots[divideSlot].wiring.inputSourceIndices == nullptr) {
    return false;
  }
  const int numeratorSource =
      slots[divideSlot].wiring.inputSourceIndices[0];
  const int sqrtSlot = findProducerSlot(
      slots, divideSlot, slots[divideSlot].wiring.inputSourceIndices[1]);
  if (sqrtSlot < 0 || nnapiOpKey(slots[sqrtSlot].ident.opName) != "sqrt" ||
      slots[sqrtSlot].wiring.numInputs != 1 ||
      slots[sqrtSlot].wiring.inputSourceIndices == nullptr) {
    return false;
  }
  const int epsilonSlot = findProducerSlot(
      slots, sqrtSlot, slots[sqrtSlot].wiring.inputSourceIndices[0]);
  const std::string epsilonOp =
      epsilonSlot >= 0 ? nnapiOpKey(slots[epsilonSlot].ident.opName) : "";
  if (epsilonSlot < 0 ||
      (epsilonOp != "add_scalar" && epsilonOp != "add") ||
      slots[epsilonSlot].wiring.numInputs < 1 ||
      slots[epsilonSlot].wiring.inputSourceIndices == nullptr) {
    return false;
  }
  const int meanSlot = findProducerSlot(
      slots, epsilonSlot, slots[epsilonSlot].wiring.inputSourceIndices[0]);
  const std::string meanOp =
      meanSlot >= 0 ? nnapiOpKey(slots[meanSlot].ident.opName) : "";
  if (meanSlot < 0 ||
      (meanOp != "reduce_mean" && meanOp != "reduce_mean_bp") ||
      slots[meanSlot].wiring.numInputs < 1 ||
      slots[meanSlot].wiring.inputSourceIndices == nullptr) {
    return false;
  }
  const int squareSlot = findProducerSlot(
      slots, meanSlot, slots[meanSlot].wiring.inputSourceIndices[0]);
  if (squareSlot < 0 ||
      nnapiOpKey(slots[squareSlot].ident.opName) != "multiply" ||
      slots[squareSlot].wiring.numInputs != 2 ||
      slots[squareSlot].wiring.inputSourceIndices == nullptr) {
    return false;
  }
  const int firstSquareSource =
      slots[squareSlot].wiring.inputSourceIndices[0];
  return firstSquareSource == slots[squareSlot].wiring.inputSourceIndices[1] &&
         firstSquareSource == numeratorSource;
}

static bool collectPointwiseDimensions(
    NDArray* array, std::vector<LongType>& frameworkDimensions,
    std::vector<LongType>& nnapiDimensions, std::string& reason) {
  if (array == nullptr || array->isEmpty() ||
      (array->dataType() != DataType::FLOAT32 &&
       array->dataType() != DataType::HALF)) {
    reason = "signed pointwise tensors must be non-empty FLOAT32 or HALF arrays";
    return false;
  }
  const int rank = array->rankOf();
  if (rank < 0 || rank > 4) {
    reason = "signed pointwise tensor rank must be between zero and four";
    return false;
  }
  frameworkDimensions.resize(static_cast<size_t>(rank));
  nnapiDimensions.resize(static_cast<size_t>(rank == 0 ? 1 : rank));
  if (rank == 0) {
    nnapiDimensions[0] = 1;
    return true;
  }
  for (int dimension = 0; dimension < rank; ++dimension) {
    const LongType value = array->sizeAt(dimension);
    if (value <= 0 ||
        static_cast<unsigned long long>(value) >
            static_cast<unsigned long long>(
                std::numeric_limits<uint32_t>::max())) {
      reason = "signed pointwise tensor dimensions must fit positive uint32 values";
      return false;
    }
    frameworkDimensions[static_cast<size_t>(dimension)] = value;
    nnapiDimensions[static_cast<size_t>(dimension)] = value;
  }
  return true;
}

static bool broadcastPointwiseDimensions(
    const std::vector<LongType>& left, const std::vector<LongType>& right,
    std::vector<LongType>& output) {
  const size_t outputRank = std::max(left.size(), right.size());
  if (outputRank > 4) return false;
  output.assign(outputRank, 1);
  for (size_t offset = 0; offset < outputRank; ++offset) {
    const LongType leftValue =
        offset < left.size() ? left[left.size() - 1 - offset] : 1;
    const LongType rightValue =
        offset < right.size() ? right[right.size() - 1 - offset] : 1;
    if (leftValue != rightValue && leftValue != 1 && rightValue != 1) {
      return false;
    }
    output[outputRank - 1 - offset] = std::max(leftValue, rightValue);
  }
  return true;
}

struct SignedPointwiseOperandContract {
  int sourceIndex = 0;
  DataType sourceDataType = DataType::UNKNOWN;
  NDArray* array = nullptr;
  std::vector<LongType> frameworkDimensions;
  std::vector<LongType> nnapiDimensions;
  float observedAbsoluteMaximum = 0.0f;
  float admittedAbsoluteMaximum = 0.0f;
  float scale = 0.0f;
  int32_t zeroPoint = 0;
};

struct SignedPointwiseLoweringContract {
  std::map<int, SignedPointwiseOperandContract> operands;
  std::string loweringIdentity;
};

using PublishedBoundaryLookup = std::function<bool(
    int, NDArray*, float&, float&, int32_t&)>;

static bool resolveSignedPointwiseLoweringContract(
    NativeSlot* slots, int startSlot, int endSlot, NDArray** externalInputs,
    int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    const PublishedBoundaryLookup& publishedBoundaryLookup,
    SignedPointwiseLoweringContract& contract, std::string& reason) {
  if (!isSignedPointwiseSegment(slots, startSlot, endSlot)) {
    reason = "segment is not a pure ADD/MUL/LOGISTIC signed pointwise range";
    return false;
  }

  auto ensureSource = [&](int sourceIndex)
      -> SignedPointwiseOperandContract* {
    auto existing = contract.operands.find(sourceIndex);
    if (existing != contract.operands.end()) return &existing->second;
    NDArray* array = resolveNnapiSourceArray(
        sourceIndex, externalInputs, numExternalInputs, outputSlots,
        totalOutputSlots);
    SignedPointwiseOperandContract operand;
    operand.sourceIndex = sourceIndex;
    operand.array = array;
    operand.sourceDataType =
        array != nullptr ? array->dataType() : DataType::UNKNOWN;
    if (!collectPointwiseDimensions(array, operand.frameworkDimensions,
                                    operand.nnapiDimensions, reason)) {
      return nullptr;
    }
    const bool inheritedBoundary = publishedBoundaryLookup &&
        publishedBoundaryLookup(
            sourceIndex, array, operand.admittedAbsoluteMaximum,
            operand.scale, operand.zeroPoint);
    if (!inheritedBoundary) {
      if (sourceIndex >= 0) {
        const int producerSlot =
            findProducerSlot(slots, startSlot, sourceIndex);
        if (producerSlot >= 0 &&
            nnapiOpKey(slots[producerSlot].ident.opName) == "ggml_qmatmul") {
          reason =
              "signed pointwise internal qmatmul input requires an "
              "inherited compiled boundary";
          return nullptr;
        }
        if (isRmsNormalizationOutputSource(slots, startSlot, sourceIndex)) {
          reason =
              "signed pointwise RMS-normalization input requires "
              "precision-preserving replay";
          return nullptr;
        }
        if (producerSlot < 0 || !slots[producerSlot].frozenConstantSlot()) {
          reason =
              "signed pointwise dynamic internal input requires an inherited "
              "compiled boundary or precision-preserving replay";
          return nullptr;
        }
      }
      float observedScale = 0.0f;
      if (!derivePlanSymmetricInt8Scale(
              array, operand.observedAbsoluteMaximum, observedScale, reason)) {
        return nullptr;
      }
      if (!deriveGuardedCalibrationBucket(
              operand.observedAbsoluteMaximum, observedScale,
              operand.admittedAbsoluteMaximum, operand.scale, reason)) {
        return nullptr;
      }
    } else {
      operand.observedAbsoluteMaximum = operand.admittedAbsoluteMaximum;
      DSP_DIAG(
          COMPILE,
          "NNAPI_INHERITED_BOUNDARY source_slot=%d admitted_absmax=%.8g "
          "scale=%.8g zero_point=%d",
          sourceIndex, operand.admittedAbsoluteMaximum, operand.scale,
          operand.zeroPoint);
    }
    auto inserted = contract.operands.emplace(sourceIndex, std::move(operand));
    return &inserted.first->second;
  };

  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    NativeSlot& slot = slots[slotIndex];
    const std::string opName = nnapiOpKey(slot.ident.opName);
    const bool logistic = opName == "sigmoid";
    const int expectedInputs = logistic ? 1 : 2;
    if (slot.wiring.numInputs != expectedInputs ||
        slot.wiring.numOutputs != 1 ||
        slot.wiring.inputSourceIndices == nullptr ||
        slot.wiring.outputSlotIndices == nullptr ||
        slot.args.numIArgs != 0 || slot.args.numTArgs != 0 ||
        slot.args.numBArgs != 0 || slot.args.numDArgs != 0 ||
        slot.args.numSArgs != 0) {
      reason = "signed pointwise slot has unsupported wiring or arguments";
      return false;
    }

    SignedPointwiseOperandContract* first =
        ensureSource(slot.wiring.inputSourceIndices[0]);
    if (first == nullptr) return false;
    SignedPointwiseOperandContract* second = nullptr;
    if (!logistic) {
      second = ensureSource(slot.wiring.inputSourceIndices[1]);
      if (second == nullptr) return false;
    }

    const int outputSource = slot.wiring.outputSlotIndices[0];
    NDArray* outputArray = resolveNnapiSourceArray(
        outputSource, externalInputs, numExternalInputs, outputSlots,
        totalOutputSlots);
    SignedPointwiseOperandContract output;
    output.sourceIndex = outputSource;
    output.array = outputArray;
    output.sourceDataType =
        outputArray != nullptr ? outputArray->dataType() : DataType::UNKNOWN;
    if (!collectPointwiseDimensions(outputArray, output.frameworkDimensions,
                                    output.nnapiDimensions, reason)) {
      return false;
    }
    if (logistic) {
      if (first->frameworkDimensions != output.frameworkDimensions ||
          outputArray == nullptr) {
        reason = "LOGISTIC output shape is invalid";
        return false;
      }
      output.admittedAbsoluteMaximum = 1.0f;
      output.observedAbsoluteMaximum = output.admittedAbsoluteMaximum;
      output.scale = 1.0f / 256.0f;
      output.zeroPoint = -128;
    } else {
      std::vector<LongType> broadcastDimensions;
      if (!broadcastPointwiseDimensions(first->frameworkDimensions,
                                        second->frameworkDimensions,
                                        broadcastDimensions) ||
          broadcastDimensions != output.frameworkDimensions) {
        reason = "ADD/MUL output shape does not match NNAPI broadcasting";
        return false;
      }
      const double admitted = opName == "add"
                                  ? static_cast<double>(
                                        first->admittedAbsoluteMaximum) +
                                        static_cast<double>(
                                            second->admittedAbsoluteMaximum)
                                  : static_cast<double>(
                                        first->admittedAbsoluteMaximum) *
                                        static_cast<double>(
                                            second->admittedAbsoluteMaximum);
      if (!std::isfinite(admitted) || admitted < 0.0 ||
          admitted > std::numeric_limits<float>::max()) {
        reason = "ADD/MUL propagated calibration range is invalid";
        return false;
      }
      output.admittedAbsoluteMaximum = static_cast<float>(admitted);
      output.observedAbsoluteMaximum = output.admittedAbsoluteMaximum;
      output.scale = sd::ops::helpers::symmetricInt8ScaleFromAbsMax(
          output.admittedAbsoluteMaximum);
      if (opName == "multiply" || opName == "mul") {
        const float inputScaleProduct = first->scale * second->scale;
        if (!std::isfinite(inputScaleProduct) || inputScaleProduct <= 0.0f) {
          reason = "MUL input scale product is invalid";
          return false;
        }
        if (!(output.scale > inputScaleProduct)) {
          output.scale = std::nextafter(
              inputScaleProduct, std::numeric_limits<float>::infinity());
        }
      }
      if (!std::isfinite(output.scale) || output.scale <= 0.0f) {
        reason = "ADD/MUL output scale is invalid";
        return false;
      }
      output.zeroPoint = 0;
    }
    contract.operands[outputSource] = std::move(output);
  }

  StableDigest256 digest;
  digest.mixString(kTensorG3SignedPointwiseLoweringAbi);
  digest.mixValue(startSlot);
  digest.mixValue(endSlot);
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    digest.mixString(nnapiOpKey(slots[slotIndex].ident.opName));
    for (int inputIndex = 0;
         inputIndex < slots[slotIndex].wiring.numInputs; ++inputIndex) {
      digest.mixValue(slots[slotIndex].wiring.inputSourceIndices[inputIndex]);
    }
    digest.mixValue(slots[slotIndex].wiring.outputSlotIndices[0]);
  }
  for (const auto& entry : contract.operands) {
    const auto& operand = entry.second;
    digest.mixValue(operand.sourceIndex);
    digest.mixValue(operand.sourceDataType);
    for (LongType dimension : operand.frameworkDimensions) {
      digest.mixValue(dimension);
    }
    digest.mixValue(operand.admittedAbsoluteMaximum);
    digest.mixValue(operand.scale);
    digest.mixValue(operand.zeroPoint);
  }
  contract.loweringIdentity = digest.hex();
  return true;
}

static float q4KFp16ToFloat(uint16_t value) {
  const uint32_t sign = (value >> 15) & 1U;
  uint32_t exponent = (value >> 10) & 0x1fU;
  uint32_t mantissa = value & 0x3ffU;
  if (exponent == 0) {
    if (mantissa == 0) {
      const uint32_t result = sign << 31;
      float converted;
      std::memcpy(&converted, &result, sizeof(converted));
      return converted;
    }
    int adjustedExponent = -14;
    while ((mantissa & 0x400U) == 0) {
      mantissa <<= 1;
      --adjustedExponent;
    }
    mantissa &= 0x3ffU;
    const uint32_t result = (sign << 31) |
                            (static_cast<uint32_t>(adjustedExponent + 127) << 23) |
                            (mantissa << 13);
    float converted;
    std::memcpy(&converted, &result, sizeof(converted));
    return converted;
  }
  if (exponent == 31) {
    const uint32_t result = (sign << 31) | 0x7f800000U | (mantissa << 13);
    float converted;
    std::memcpy(&converted, &result, sizeof(converted));
    return converted;
  }
  const uint32_t result = (sign << 31) | ((exponent + 112U) << 23) |
                          (mantissa << 13);
  float converted;
  std::memcpy(&converted, &result, sizeof(converted));
  return converted;
}

static void getQ4KScaleAndMin(int index, const uint8_t* values,
                             int& scale, int& minimum) {
  if (index < 4) {
    scale = values[index] & 63;
    minimum = values[index + 4] & 63;
  } else {
    scale = (values[index + 4] & 0x0f) |
            (((values[index - 4] >> 6) & 3) << 4);
    minimum = ((values[index + 4] >> 4) & 0x0f) |
              (((values[index] >> 6) & 3) << 4);
  }
}

static bool decodeQ4KBlock(const uint8_t* block, float* output) {
  uint16_t scaleBits = 0;
  uint16_t minimumBits = 0;
  std::memcpy(&scaleBits, block, sizeof(scaleBits));
  std::memcpy(&minimumBits, block + sizeof(scaleBits), sizeof(minimumBits));
  const float scaleBase = q4KFp16ToFloat(scaleBits);
  const float minimumBase = q4KFp16ToFloat(minimumBits);
  if (!std::isfinite(scaleBase) || !std::isfinite(minimumBase)) return false;

  const uint8_t* scales = block + 4;
  const uint8_t* quants = block + 16;
  int scaleIndex = 0;
  for (int elementBase = 0; elementBase < 256;
       elementBase += 64, scaleIndex += 2) {
    int firstScale = 0;
    int firstMinimum = 0;
    int secondScale = 0;
    int secondMinimum = 0;
    getQ4KScaleAndMin(scaleIndex, scales, firstScale, firstMinimum);
    getQ4KScaleAndMin(scaleIndex + 1, scales, secondScale, secondMinimum);
    const float firstMultiplier = scaleBase * firstScale;
    const float firstOffset = minimumBase * firstMinimum;
    const float secondMultiplier = scaleBase * secondScale;
    const float secondOffset = minimumBase * secondMinimum;
    const int quantOffset = elementBase / 2;
    for (int element = 0; element < 32; ++element) {
      output[elementBase + element] =
          firstMultiplier * (quants[quantOffset + element] & 0x0f) -
          firstOffset;
      output[elementBase + element + 32] =
          secondMultiplier * ((quants[quantOffset + element] >> 4) & 0x0f) -
          secondOffset;
    }
  }
  return true;
}

struct Q4KLoweringContract {
  int slotIndex = -1;
  int activationSourceIndex = 0;
  int packedWeightSourceIndex = 0;
  int outputSlotIndex = -1;
  LongType outputChannels = 0;
  LongType inputChannels = 0;
  DataType outputDataType = DataType::UNKNOWN;
  NDArray* activations = nullptr;
  NDArray* packedWeights = nullptr;
  NDArray* output = nullptr;
  std::vector<LongType> nnapiInputDimensions;
  std::vector<LongType> nnapiOutputDimensions;
  std::vector<uint8_t> packedWeightSnapshot;
  float activationAbsoluteMaximum = 0.0f;
  float outputAbsoluteMaximum = 0.0f;
  float activationScale = 0.0f;
  float outputScale = 0.0f;
  std::string packedWeightDigest;
  std::string sourceLoweringIdentity;
};

struct ConvertedQ4KWeights {
  std::vector<int8_t> filter;
  std::vector<float> perChannelScales;
  std::vector<float> perChannelBiasScales;
  std::vector<int32_t> zeroBias;
  std::string loweringDigest;
};

static bool resolveQ4KLoweringContract(
    NativeSlot& slot, int slotIndex, NDArray** externalInputs,
    int numExternalInputs, NDArray** outputSlots, int totalOutputSlots,
    const PublishedBoundaryLookup& publishedBoundaryLookup,
    Q4KLoweringContract& contract, std::string& reason) {
  if (!isQ4KQMatMul(slot)) {
    reason = "slot is not a Q4_K ggml_qmatmul";
    return false;
  }
  if (slot.wiring.numInputs != 2 || slot.wiring.numOutputs != 1 ||
      slot.wiring.inputSourceIndices == nullptr ||
      slot.wiring.outputSlotIndices == nullptr ||
      slot.wiring.inputSourceTypes == nullptr) {
    reason = "Q4_K lowering requires two inputs, one output, and source metadata";
    return false;
  }
  if (slot.args.numTArgs != 0 || slot.args.numBArgs != 0 ||
      slot.args.numDArgs != 0) {
    reason = "Q4_K lowering accepts integer arguments and finalized calibration metadata only";
    return false;
  }
  FinalizedQ4KCalibration finalizedCalibration;
  if (!parseFinalizedQ4KCalibration(slot, finalizedCalibration, reason)) {
    return false;
  }

  const LongType outputChannels = slot.args.iArgs[1];
  const LongType inputChannels = slot.args.iArgs[2];
  const int outputTypeArgument = static_cast<int>(slot.args.iArgs[3]);
  if (outputChannels <= 0 || inputChannels <= 0 || inputChannels % 256 != 0 ||
      (outputTypeArgument != 0 && outputTypeArgument != 1)) {
    reason = "invalid Q4_K N, K, or output dtype argument";
    return false;
  }
  constexpr LongType kMaxSafeInt32Accumulation =
      static_cast<LongType>(std::numeric_limits<int32_t>::max()) / (127 * 127);
  if (inputChannels > kMaxSafeInt32Accumulation) {
    reason = "Q4_K inner dimension can overflow signed INT32 accumulation";
    return false;
  }
  if (static_cast<unsigned long long>(outputChannels) >
          static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max()) ||
      static_cast<unsigned long long>(inputChannels) >
          static_cast<unsigned long long>(std::numeric_limits<uint32_t>::max())) {
    reason = "Q4_K dimensions exceed NNAPI uint32 dimensions";
    return false;
  }

  const int activationSource = slot.wiring.inputSourceIndices[0];
  const int packedWeightSource = slot.wiring.inputSourceIndices[1];
  const int8_t packedWeightSourceType = slot.wiring.inputSourceTypes[1];
  if (packedWeightSource >= 0 || packedWeightSourceType != SOURCE_CONSTANT) {
    reason = "Q4_K packed weights must be an immutable external constant";
    return false;
  }

  NDArray* activations = resolveNnapiSourceArray(
      activationSource, externalInputs, numExternalInputs, outputSlots,
      totalOutputSlots);
  NDArray* packedWeights = resolveNnapiSourceArray(
      packedWeightSource, externalInputs, numExternalInputs, outputSlots,
      totalOutputSlots);
  const int outputSlotIndex = slot.wiring.outputSlotIndices[0];
  NDArray* output = resolveNnapiSourceArray(
      outputSlotIndex, externalInputs, numExternalInputs, outputSlots,
      totalOutputSlots);
  if (activations == nullptr || packedWeights == nullptr || output == nullptr) {
    reason = "Q4_K lowering encountered an unresolved activation, weight, or output";
    return false;
  }
  if ((activations->dataType() != DataType::FLOAT32 &&
       activations->dataType() != DataType::HALF) ||
      (activations->rankOf() != 2 && activations->rankOf() != 3) ||
      activations->sizeAt(activations->rankOf() - 1) != inputChannels) {
    reason = "Q4_K activation dtype/rank/inner dimension is unsupported";
    return false;
  }
  if (packedWeights->dataType() != DataType::INT8 ||
      packedWeights->rankOf() != 1) {
    reason = "Q4_K packed weight must be a rank-1 INT8 byte tensor";
    return false;
  }
  const DataType expectedOutputType =
      outputTypeArgument == 1 ? DataType::HALF : DataType::FLOAT32;
  if (output->dataType() != expectedOutputType ||
      output->rankOf() != activations->rankOf()) {
    reason = "Q4_K output dtype/rank does not match its declared contract";
    return false;
  }
  for (int dimension = 0; dimension < activations->rankOf() - 1; ++dimension) {
    if (output->sizeAt(dimension) != activations->sizeAt(dimension)) {
      reason = "Q4_K output leading dimensions do not match activations";
      return false;
    }
  }
  if (output->sizeAt(output->rankOf() - 1) != outputChannels) {
    reason = "Q4_K output channel dimension does not match N";
    return false;
  }
  (void)publishedBoundaryLookup;
  contract.activationScale = finalizedCalibration.activationScale;
  contract.outputScale = finalizedCalibration.outputScale;
  contract.activationAbsoluteMaximum =
      contract.activationScale * sd::ops::helpers::SYMMETRIC_INT8_QUANT_MAX;
  contract.outputAbsoluteMaximum =
      contract.outputScale * kCompiledQ4OutputInteriorQuantMax;
  if (!std::isfinite(contract.activationAbsoluteMaximum) ||
      contract.activationAbsoluteMaximum <= 0.0f ||
      !std::isfinite(contract.outputAbsoluteMaximum) ||
      contract.outputAbsoluteMaximum <= 0.0f) {
    reason = "Q4_K finalized calibration envelope is invalid";
    return false;
  }
  DSP_DIAG(
      COMPILE,
      "NNAPI_FINALIZED_Q4K_CALIBRATION slot=%d samples=%d dataset=%s "
      "activation_scale=%.8g output_scale=%.8g",
      slotIndex, finalizedCalibration.sampleCount,
      finalizedCalibration.datasetSha256.c_str(), contract.activationScale,
      contract.outputScale);

  const LongType blocksPerRow = inputChannels / 256;
  if (blocksPerRow > std::numeric_limits<LongType>::max() /
                         sd::ops::helpers::GGML_QMM_BLOCK_Q4_K ||
      outputChannels > std::numeric_limits<LongType>::max() /
                           (blocksPerRow *
                            sd::ops::helpers::GGML_QMM_BLOCK_Q4_K)) {
    reason = "Q4_K packed byte count overflows LongType";
    return false;
  }
  const LongType expectedBytes =
      outputChannels * blocksPerRow *
      sd::ops::helpers::GGML_QMM_BLOCK_Q4_K;
  if (packedWeights->lengthOf() != expectedBytes) {
    reason = "Q4_K packed byte count does not match N and K";
    return false;
  }
  if (outputChannels > std::numeric_limits<LongType>::max() / inputChannels) {
    reason = "Q4_K converted filter size overflows LongType";
    return false;
  }
  const LongType convertedElements = outputChannels * inputChannels;
  if (static_cast<unsigned long long>(convertedElements) >
      static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
    reason = "Q4_K converted filter exceeds addressable storage";
    return false;
  }

  packedWeights->syncToHost();
  NDArray* packedCopy = nullptr;
  NDArray* packedDense = packedWeights;
  if (!isDenseCOrder(packedWeights)) {
    // dup() already returns an owned, populated NDArray*; take it directly. Wrapping it
    // in `new NDArray(...)` would allocate independent uninitialized storage instead of
    // the dense copy, corrupting the snapshot/digest below.
    packedCopy = packedWeights->dup('c');
    packedDense = packedCopy;
  }
  StableDigest256 packedDigest;
  packedDigest.mixString(kTensorG3Q4LoweringAbi);
  packedDigest.mixValue(outputChannels);
  packedDigest.mixValue(inputChannels);
  contract.packedWeightSnapshot.resize(static_cast<size_t>(expectedBytes));
  std::memcpy(contract.packedWeightSnapshot.data(), packedDense->buffer(),
              contract.packedWeightSnapshot.size());
  delete packedCopy;
  packedDigest.mix(contract.packedWeightSnapshot.data(),
                   contract.packedWeightSnapshot.size());
  contract.packedWeightDigest = packedDigest.hex();
  StableDigest256 sourceLoweringDigest;
  sourceLoweringDigest.mixString(kTensorG3Q4LoweringAbi);
  sourceLoweringDigest.mixString(contract.packedWeightDigest);
  sourceLoweringDigest.mixValue(contract.activationScale);
  sourceLoweringDigest.mixValue(contract.outputScale);
  sourceLoweringDigest.mixValue(contract.activationAbsoluteMaximum);
  sourceLoweringDigest.mixValue(contract.outputAbsoluteMaximum);
  sourceLoweringDigest.mixValue(finalizedCalibration.sampleCount);
  sourceLoweringDigest.mixString(finalizedCalibration.datasetSha256);
  contract.sourceLoweringIdentity = sourceLoweringDigest.hex();

  contract.slotIndex = slotIndex;
  contract.activationSourceIndex = activationSource;
  contract.packedWeightSourceIndex = packedWeightSource;
  contract.outputSlotIndex = outputSlotIndex;
  contract.outputChannels = outputChannels;
  contract.inputChannels = inputChannels;
  contract.outputDataType = expectedOutputType;
  contract.activations = activations;
  contract.packedWeights = packedWeights;
  contract.output = output;
  if (activations->rankOf() == 2) {
    contract.nnapiInputDimensions =
        {1, activations->sizeAt(0), 1, inputChannels};
    contract.nnapiOutputDimensions =
        {1, activations->sizeAt(0), 1, outputChannels};
  } else {
    contract.nnapiInputDimensions =
        {activations->sizeAt(0), activations->sizeAt(1), 1, inputChannels};
    contract.nnapiOutputDimensions =
        {activations->sizeAt(0), activations->sizeAt(1), 1, outputChannels};
  }
  return true;
}

static bool convertQ4KWeights(const Q4KLoweringContract& contract,
                              ConvertedQ4KWeights& converted,
                              std::string& reason) {
  if (contract.packedWeightSnapshot.empty()) {
    reason = "Q4_K packed weight snapshot is empty";
    return false;
  }
  const auto* packedBytes = contract.packedWeightSnapshot.data();
  const LongType blocksPerRow = contract.inputChannels / 256;
  const LongType convertedElements =
      contract.outputChannels * contract.inputChannels;
  converted.filter.resize(static_cast<size_t>(convertedElements));
  converted.perChannelScales.resize(
      static_cast<size_t>(contract.outputChannels));
  converted.perChannelBiasScales.resize(
      static_cast<size_t>(contract.outputChannels));
  converted.zeroBias.assign(static_cast<size_t>(contract.outputChannels), 0);

  float blockValues[256];
  for (LongType channel = 0; channel < contract.outputChannels; ++channel) {
    const uint8_t* row =
        packedBytes + static_cast<size_t>(channel * blocksPerRow) *
                          sd::ops::helpers::GGML_QMM_BLOCK_Q4_K;
    float maximumAbsoluteValue = 0.0f;
    for (LongType blockIndex = 0; blockIndex < blocksPerRow; ++blockIndex) {
      if (!decodeQ4KBlock(
              row + static_cast<size_t>(blockIndex) *
                        sd::ops::helpers::GGML_QMM_BLOCK_Q4_K,
              blockValues)) {
        reason = "Q4_K block contains a non-finite scale";
        return false;
      }
      for (float value : blockValues) {
        if (!std::isfinite(value)) {
          reason = "Q4_K block dequantizes to a non-finite value";
          return false;
        }
        maximumAbsoluteValue = std::max(maximumAbsoluteValue, std::abs(value));
      }
    }
    const float channelScale =
        sd::ops::helpers::symmetricInt8ScaleFromAbsMax(
            maximumAbsoluteValue);
    if (!std::isfinite(channelScale) || channelScale <= 0.0f) {
      reason = "Q4_K channel produced an invalid symmetric scale";
      return false;
    }
    converted.perChannelScales[static_cast<size_t>(channel)] = channelScale;
    const float biasScale = contract.activationScale * channelScale;
    if (!std::isfinite(biasScale) || biasScale <= 0.0f) {
      reason = "Q4_K per-channel bias scale is invalid";
      return false;
    }
    converted.perChannelBiasScales[static_cast<size_t>(channel)] = biasScale;

    int8_t* quantizedRow = converted.filter.data() +
                           static_cast<size_t>(channel * contract.inputChannels);
    for (LongType blockIndex = 0; blockIndex < blocksPerRow; ++blockIndex) {
      if (!decodeQ4KBlock(
              row + static_cast<size_t>(blockIndex) *
                        sd::ops::helpers::GGML_QMM_BLOCK_Q4_K,
              blockValues)) {
        reason = "Q4_K block changed while lowering";
        return false;
      }
      const LongType elementBase = blockIndex * 256;
      for (int element = 0; element < 256; ++element) {
        quantizedRow[elementBase + element] =
            sd::ops::helpers::quantizeSymmetricInt8(
                blockValues[element], channelScale);
      }
    }
  }

  StableDigest256 loweringDigest;
  loweringDigest.mixString(kTensorG3Q4LoweringAbi);
  loweringDigest.mixString(contract.packedWeightDigest);
  loweringDigest.mixValue(contract.outputChannels);
  loweringDigest.mixValue(contract.inputChannels);
  loweringDigest.mixValue(contract.activationScale);
  loweringDigest.mixValue(contract.outputScale);
  loweringDigest.mix(converted.filter.data(), converted.filter.size());
  loweringDigest.mix(converted.perChannelScales.data(),
                     converted.perChannelScales.size() * sizeof(float));
  loweringDigest.mix(converted.perChannelBiasScales.data(),
                     converted.perChannelBiasScales.size() * sizeof(float));
  loweringDigest.mix(converted.zeroBias.data(),
                     converted.zeroBias.size() * sizeof(int32_t));
  converted.loweringDigest = loweringDigest.hex();
  return true;
}

struct EmbeddingLookupContract {
  bool valid = false;
  bool flattenLookups = false;
  LongType lookupCount = 0;
  std::vector<LongType> flattenedOutputDimensions;
};

static EmbeddingLookupContract getEmbeddingLookupContract(
    NDArray* values, NDArray* lookups, NDArray* output, int axis) {
  EmbeddingLookupContract contract;
  if (values == nullptr || lookups == nullptr || output == nullptr || axis != 0 ||
      values->rankOf() < 2 || lookups->rankOf() < 1 ||
      (lookups->dataType() != DataType::INT32 &&
       lookups->dataType() != DataType::INT64) ||
      output->dataType() != values->dataType() ||
      output->rankOf() != lookups->rankOf() + values->rankOf() - 1) {
    return contract;
  }

  for (int dimension = 0; dimension < lookups->rankOf(); ++dimension) {
    if (output->sizeAt(dimension) != lookups->sizeAt(dimension)) {
      return contract;
    }
  }
  for (int dimension = 1; dimension < values->rankOf(); ++dimension) {
    const int outputDimension = lookups->rankOf() + dimension - 1;
    if (output->sizeAt(outputDimension) != values->sizeAt(dimension)) {
      return contract;
    }
  }

  const LongType lookupCount = lookups->lengthOf();
  if (lookupCount <= 0 ||
      static_cast<unsigned long long>(lookupCount) >
          static_cast<unsigned long long>(std::numeric_limits<int32_t>::max())) {
    return contract;
  }

  contract.valid = true;
  contract.flattenLookups = lookups->rankOf() != 1;
  contract.lookupCount = lookupCount;
  contract.flattenedOutputDimensions.push_back(lookupCount);
  for (int dimension = 1; dimension < values->rankOf(); ++dimension) {
    contract.flattenedOutputDimensions.push_back(values->sizeAt(dimension));
  }
  return contract;
}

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
  switch (dt) {
    case DataType::FLOAT32: return ANEURALNETWORKS_TENSOR_FLOAT32;
    case DataType::HALF:    return ANEURALNETWORKS_TENSOR_FLOAT16;
    case DataType::INT32:   return ANEURALNETWORKS_TENSOR_INT32;
    case DataType::BOOL:    return ANEURALNETWORKS_TENSOR_BOOL8;
    // INT8/UINT8 are deliberately not mapped. This backend has no quantization
    // parameter plumbing (scale/zero-point), and declaring QUANT8 operands with
    // scale = 0 would be an invalid model. Unsupported non-floating types are
    // rejected during model construction instead of silently reinterpreted.
    default:                return -1;
  }
}

bool NnapiGraphBackend::isNnapiSupportedType(DataType dt) {
  return toNnapiOperandType(dt) >= 0;
}

// ─── Op mapping table ───────────────────────────────────────────────────────

int NnapiGraphBackend::getNnapiOpCode(const std::string& opName) {
  std::string name = nnapiOpKey(opName);

  // ── NNAPI 1.0 (API 27+) ──────────────────────────────────────────────

  // Binary elementwise
  if (name == "add")         return ANEURALNETWORKS_ADD;
  if (name == "subtract") return ANEURALNETWORKS_SUB;
  if (name == "multiply") return ANEURALNETWORKS_MUL;
  if (name == "divide" || name == "realdiv")
                             return ANEURALNETWORKS_DIV;

  // Activations
  if (name == "relu")        return ANEURALNETWORKS_RELU;
  if (name == "relu6")       return ANEURALNETWORKS_RELU6;
  if (name == "sigmoid")
                             return ANEURALNETWORKS_LOGISTIC;
  if (name == "tanh")        return ANEURALNETWORKS_TANH;

  // Normalization
  if (name == "softmax")     return ANEURALNETWORKS_SOFTMAX;
  if (name == "lrn" || name == "local_response_normalization")
                             return ANEURALNETWORKS_LOCAL_RESPONSE_NORMALIZATION;

  // Convolution
  // Q4_K ggml_qmatmul is lowered by this backend to a quantized 1x1
  // convolution. Packed GGML bytes never enter the generic operand path.
  if (name == "ggml_qmatmul")
                             return ANEURALNETWORKS_CONV_2D;
  if (name == "conv2d")      return ANEURALNETWORKS_CONV_2D;
  if (name == "depthwise_conv2d" || name == "sconv2d")
                             return ANEURALNETWORKS_DEPTHWISE_CONV_2D;

  // Pooling
  if (name == "avgpool2d")
                             return ANEURALNETWORKS_AVERAGE_POOL_2D;
  if (name == "maxpool2d")
                             return ANEURALNETWORKS_MAX_POOL_2D;

  // FC
  if (name == "xw_plus_b")
                             return ANEURALNETWORKS_FULLY_CONNECTED;

  // Shape / data movement (basic)
  if (name == "reshape")     return ANEURALNETWORKS_RESHAPE;
  if (name == "concat")
                             return ANEURALNETWORKS_CONCATENATION;
  if (name == "floor")       return ANEURALNETWORKS_FLOOR;

  // Space transforms
  if (name == "space_to_depth")
                             return ANEURALNETWORKS_SPACE_TO_DEPTH;
  if (name == "depth_to_space")
                             return ANEURALNETWORKS_DEPTH_TO_SPACE;

  // ── NNAPI 1.1 (API 28+) ──────────────────────────────────────────────
  if (name == "batch_to_space" || name == "batch_to_space_nd")
                             return ANEURALNETWORKS_BATCH_TO_SPACE_ND;
  if (name == "space_to_batch" || name == "space_to_batch_nd")
                             return ANEURALNETWORKS_SPACE_TO_BATCH_ND;
  if (name == "squeeze")     return ANEURALNETWORKS_SQUEEZE;
  if (name == "strided_slice" || name == "slice")
                             return ANEURALNETWORKS_STRIDED_SLICE;
  if (name == "transpose" || name == "permute")
                             return ANEURALNETWORKS_TRANSPOSE;
  if (name == "pad")         return ANEURALNETWORKS_PAD;
  if (name == "reduce_mean" || name == "mean")
                             return ANEURALNETWORKS_MEAN;

  // ── NNAPI 1.2 (API 29+) ──────────────────────────────────────────────

  // Unary elementwise
  if (name == "abs")         return ANEURALNETWORKS_ABS;
  if (name == "exp")         return ANEURALNETWORKS_EXP;
  if (name == "log")         return ANEURALNETWORKS_LOG;
  if (name == "neg")         return ANEURALNETWORKS_NEG;
  if (name == "sqrt")        return ANEURALNETWORKS_SQRT;
  if (name == "rsqrt")       return ANEURALNETWORKS_RSQRT;
  if (name == "sin")         return ANEURALNETWORKS_SIN;

  // Binary elementwise
  if (name == "maximum")     return ANEURALNETWORKS_MAXIMUM;
  if (name == "minimum")     return ANEURALNETWORKS_MINIMUM;
  if (name == "Pow")         return ANEURALNETWORKS_POW;

  // Comparison
  if (name == "less")        return ANEURALNETWORKS_LESS;
  if (name == "less_equal")  return ANEURALNETWORKS_LESS_EQUAL;
  if (name == "greater")     return ANEURALNETWORKS_GREATER;
  if (name == "greater_equal") return ANEURALNETWORKS_GREATER_EQUAL;
  if (name == "equals" || name == "equal")
                             return ANEURALNETWORKS_EQUAL;
  if (name == "not_equals")
                             return ANEURALNETWORKS_NOT_EQUAL;

  // Logical
  if (name == "boolean_and") return ANEURALNETWORKS_LOGICAL_AND;
  if (name == "boolean_or")  return ANEURALNETWORKS_LOGICAL_OR;
  if (name == "boolean_not") return ANEURALNETWORKS_LOGICAL_NOT;

  // Reduction
  if (name == "reduce_sum")  return ANEURALNETWORKS_REDUCE_SUM;
  if (name == "reduce_max")  return ANEURALNETWORKS_REDUCE_MAX;
  if (name == "reduce_min")  return ANEURALNETWORKS_REDUCE_MIN;
  if (name == "reduce_prod") return ANEURALNETWORKS_REDUCE_PROD;
  if (name == "reduce_any")  return ANEURALNETWORKS_REDUCE_ANY;
  if (name == "reduce_all")  return ANEURALNETWORKS_REDUCE_ALL;

  // ArgMax/ArgMin
  if (name == "argmax")      return ANEURALNETWORKS_ARGMAX;
  if (name == "argmin")      return ANEURALNETWORKS_ARGMIN;

  // Data type
  if (name == "cast")        return ANEURALNETWORKS_CAST;

  // Select/where
  if (name == "Where" || name == "where_np" || name == "select")
                             return ANEURALNETWORKS_SELECT;

  // Data movement
  if (name == "gather")      return ANEURALNETWORKS_GATHER;
  if (name == "expand_dims") return ANEURALNETWORKS_EXPAND_DIMS;
  if (name == "tile")        return ANEURALNETWORKS_TILE;
  if (name == "split" || name == "split_v")
                             return ANEURALNETWORKS_SPLIT;

  // Resize
  if (name == "resize_bilinear")
                             return ANEURALNETWORKS_RESIZE_BILINEAR;
  if (name == "resize_nearest_neighbor")
                             return ANEURALNETWORKS_RESIZE_NEAREST_NEIGHBOR;

  // Transpose conv
  if (name == "deconv2d")
                             return ANEURALNETWORKS_TRANSPOSE_CONV_2D;

  // ── NNAPI 1.3 (API 30+) ──────────────────────────────────────────────
  if (name == "matmul" || name == "mmul")
                             return ANEURALNETWORKS_BATCH_MATMUL;

  return -1;  // Unmappable
}

// ─── API level requirements ─────────────────────────────────────────────────

int NnapiGraphBackend::getMinApiLevel(const std::string& opName) {
  std::string name = nnapiOpKey(opName);

  // NNAPI 1.3 (API 30)
  if (name == "matmul" || name == "mmul" || name == "ggml_qmatmul") return 30;

  // NNAPI 1.2 (API 29)
  static const std::unordered_set<std::string> api29Ops = {
      "abs", "exp", "log", "neg", "sqrt", "rsqrt", "sin",
      "maximum", "minimum", "Pow",
      "less", "less_equal", "greater", "greater_equal",
      "equals", "equal", "not_equals",
      "boolean_and", "boolean_or", "boolean_not",
      "reduce_sum", "reduce_max", "reduce_min", "reduce_prod",
      "reduce_any", "reduce_all",
      "argmax", "argmin",
      "cast",
      "Where", "where_np", "select",
      "gather", "expand_dims", "tile", "split", "split_v",
      "resize_bilinear", "resize_nearest", "resize_nearest_neighbor",
      "deconv2d", "conv2d_transpose",
  };
  if (api29Ops.count(name)) return 29;

  // NNAPI 1.1 (API 28)
  static const std::unordered_set<std::string> api28Ops = {
      "batch_to_space", "batch_to_space_nd",
      "space_to_batch", "space_to_batch_nd",
      "squeeze", "strided_slice", "slice",
      "transpose", "permute", "pad",
      "reduce_mean", "mean",
  };
  if (api28Ops.count(name)) return 28;

  // NNAPI 1.0 (API 27) — everything else we map
  return 27;
}

// ─── Concrete lowering contract ──────────────────────────────────────────────

bool NnapiGraphBackend::validateSlotContract(const NativeSlot& slot, int nnapiOp,
                                             std::string& reason) {
  const auto& wiring = slot.wiring;
  const auto& args = slot.args;

  if (wiring.numInputs < 0 || wiring.numOutputs < 0 || args.numIArgs < 0 ||
      args.numTArgs < 0 || args.numBArgs < 0 || args.numDArgs < 0 ||
      args.numSArgs < 0) {
    reason = "negative wiring or argument count";
    return false;
  }
  if ((wiring.numInputs > 0 && wiring.inputSourceIndices == nullptr) ||
      (wiring.numOutputs > 0 && wiring.outputSlotIndices == nullptr) ||
      (args.numIArgs > 0 && args.iArgs == nullptr) ||
      (args.numTArgs > 0 && args.tArgs == nullptr) ||
      (args.numBArgs > 0 && args.bArgs == nullptr) ||
      (args.numDArgs > 0 && args.dArgs == nullptr) ||
      (args.numSArgs > 0 && args.sArgs == nullptr)) {
    reason = "non-zero count has a null backing buffer";
    return false;
  }

  auto fail = [&](const char* message) {
    reason = message;
    return false;
  };
  auto oneOutput = [&]() {
    return wiring.numOutputs == 1 || fail("lowering requires exactly one output");
  };
  auto noArgs = [&]() {
    return (args.numIArgs == 0 && args.numTArgs == 0 && args.numBArgs == 0 &&
            args.numDArgs == 0 && args.numSArgs == 0) ||
           fail("unexpected op arguments are not consumed by the lowering");
  };
  auto exactInputs = [&](int count) {
    return wiring.numInputs == count || fail("unexpected data-input count");
  };

  if (nnapiOpKey(slot.ident.opName) == "ggml_qmatmul") {
    if (!exactInputs(2) || !oneOutput()) return false;
    if (args.numIArgs != 4 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0) {
      return fail("Q4_K ggml_qmatmul requires four integer arguments and finalized calibration metadata");
    }
    if (args.iArgs[0] != 8 || args.iArgs[1] <= 0 || args.iArgs[2] <= 0 ||
        args.iArgs[2] % 256 != 0 ||
        (args.iArgs[3] != 0 && args.iArgs[3] != 1)) {
      return fail("only a valid Q4_K ggml_qmatmul contract is lowerable");
    }
    if (wiring.inputSourceTypes == nullptr ||
        wiring.inputSourceIndices[1] >= 0 ||
        wiring.inputSourceTypes[1] != SOURCE_CONSTANT) {
      return fail("Q4_K lowering requires immutable external packed weights");
    }
    return true;
  }

  const bool binary =
      nnapiOp == ANEURALNETWORKS_ADD || nnapiOp == ANEURALNETWORKS_SUB ||
      nnapiOp == ANEURALNETWORKS_MUL || nnapiOp == ANEURALNETWORKS_DIV ||
      nnapiOp == ANEURALNETWORKS_MAXIMUM || nnapiOp == ANEURALNETWORKS_MINIMUM ||
      nnapiOp == ANEURALNETWORKS_POW || nnapiOp == ANEURALNETWORKS_LESS ||
      nnapiOp == ANEURALNETWORKS_LESS_EQUAL || nnapiOp == ANEURALNETWORKS_GREATER ||
      nnapiOp == ANEURALNETWORKS_GREATER_EQUAL || nnapiOp == ANEURALNETWORKS_EQUAL ||
      nnapiOp == ANEURALNETWORKS_NOT_EQUAL || nnapiOp == ANEURALNETWORKS_LOGICAL_AND ||
      nnapiOp == ANEURALNETWORKS_LOGICAL_OR;
  if (binary) return exactInputs(2) && oneOutput() && noArgs();

  const bool unary =
      nnapiOp == ANEURALNETWORKS_RELU || nnapiOp == ANEURALNETWORKS_RELU6 ||
      nnapiOp == ANEURALNETWORKS_LOGISTIC || nnapiOp == ANEURALNETWORKS_TANH ||
      nnapiOp == ANEURALNETWORKS_FLOOR || nnapiOp == ANEURALNETWORKS_ABS ||
      nnapiOp == ANEURALNETWORKS_EXP || nnapiOp == ANEURALNETWORKS_LOG ||
      nnapiOp == ANEURALNETWORKS_NEG || nnapiOp == ANEURALNETWORKS_SQRT ||
      nnapiOp == ANEURALNETWORKS_RSQRT || nnapiOp == ANEURALNETWORKS_SIN;
  if (unary) return exactInputs(1) && oneOutput() && noArgs();

  if (nnapiOp == ANEURALNETWORKS_LOGICAL_NOT)
    return exactInputs(1) && oneOutput() && noArgs();
  if (nnapiOp == ANEURALNETWORKS_SELECT)
    return exactInputs(3) && oneOutput() && noArgs();

  if (nnapiOp == ANEURALNETWORKS_SOFTMAX) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs != 0 || args.numBArgs != 0 || args.numDArgs != 0 ||
        args.numSArgs != 0 || args.numTArgs != 0)
      return fail("softmax lowering accepts only default-axis softmax without parameters");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_BATCH_MATMUL) {
    if (!exactInputs(2) || !oneOutput()) return false;
    if (args.numBArgs > 2 || args.numIArgs != 0 || args.numTArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("batch matmul lowering accepts at most two transpose flags");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_FULLY_CONNECTED)
    return exactInputs(3) && oneOutput() && noArgs();

  if (nnapiOp == ANEURALNETWORKS_CONCATENATION) {
    if (wiring.numInputs < 2 || !oneOutput()) return false;
    if (args.numIArgs != 1 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("concat lowering requires exactly one integer axis");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_RESHAPE) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numTArgs != 0 || args.numBArgs != 0 || args.numDArgs != 0 ||
        args.numSArgs != 0)
      return fail("reshape lowering cannot consume non-integer parameters");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_TRANSPOSE) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs <= 0 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("transpose lowering requires an explicit permutation");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_GATHER) {
    if (!exactInputs(2) || !oneOutput()) return false;
    if (args.numIArgs != 1 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("gather lowering requires exactly one integer axis");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_SQUEEZE) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numTArgs != 0 || args.numBArgs != 0 || args.numDArgs != 0 ||
        args.numSArgs != 0)
      return fail("squeeze lowering accepts only integer axes");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_EXPAND_DIMS) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs != 1 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("expand_dims lowering requires exactly one integer axis");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_MEAN || nnapiOp == ANEURALNETWORKS_REDUCE_SUM ||
      nnapiOp == ANEURALNETWORKS_REDUCE_MAX || nnapiOp == ANEURALNETWORKS_REDUCE_MIN ||
      nnapiOp == ANEURALNETWORKS_REDUCE_PROD || nnapiOp == ANEURALNETWORKS_REDUCE_ANY ||
      nnapiOp == ANEURALNETWORKS_REDUCE_ALL) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs <= 0 || args.numBArgs > 1 || args.numTArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("reduce lowering requires explicit axes and an optional keep-dims flag");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_ARGMAX || nnapiOp == ANEURALNETWORKS_ARGMIN) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs != 1 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("arg reduction lowering requires exactly one integer axis");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_TILE) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs <= 0 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("tile lowering requires integer multiples");
    return true;
  }

  if (nnapiOp == ANEURALNETWORKS_SPACE_TO_DEPTH ||
      nnapiOp == ANEURALNETWORKS_DEPTH_TO_SPACE) {
    if (!exactInputs(1) || !oneOutput()) return false;
    if (args.numIArgs != 1 || args.numTArgs != 0 || args.numBArgs != 0 ||
        args.numDArgs != 0 || args.numSArgs != 0)
      return fail("space/depth lowering requires one integer block size");
    return true;
  }

  // These mappings are retained for explicit replay and future lowerers, but
  // their current parameter forms are not byte-for-byte equivalent to nd4j
  // (layout, dilation, masks, runtime shape tensors, or output-type operands).
  // Rejecting them here prevents a vendor compiler from receiving a plausible
  // but semantically wrong operation.
  reason = "mapped operation has no verified concrete NNAPI parameter contract";
  return false;
}

// ─── Construction / singleton ───────────────────────────────────────────────

bool NnapiGraphBackend::resolveRequiredAcceleratorDevice() {
#if defined(SD_NNAPI_ACCELERATOR_ONLY) && defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  requiredDeviceName_ = kRequiredNnapiAcceleratorDevice;

  uint32_t deviceCount = 0;
  int result = ANeuralNetworks_getDeviceCount(&deviceCount);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(BACKEND,
             "NNAPI_DEVICE_SELECTION_FAILED required=%s getDeviceCount=%s (%d)",
             requiredDeviceName_.c_str(), nnapiStatusName(result), result);
    return false;
  }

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

    if (std::string(deviceName) != requiredDeviceName_ ||
        deviceType != ANEURALNETWORKS_DEVICE_ACCELERATOR) {
      continue;
    }

    requiredDevice_ = device;
    selectedDeviceIndex_ = static_cast<int>(deviceIndex);
    selectedDeviceName_ = deviceName;
    selectedDeviceVersion_ = deviceVersion != nullptr ? deviceVersion : "unknown";
    selectedDeviceType_ = deviceType;
    selectedDeviceFeatureLevel_ = featureLevel;
    DSP_DIAG(BACKEND,
             "NNAPI_DEVICE_SELECTED required=%s name=%s type=%d version=%s feature_level=%lld",
             requiredDeviceName_.c_str(), selectedDeviceName_.c_str(),
             selectedDeviceType_, selectedDeviceVersion_.c_str(),
             static_cast<long long>(selectedDeviceFeatureLevel_));
    return true;
  }

  DSP_DIAG(BACKEND,
           "NNAPI_DEVICE_SELECTION_FAILED required=%s discovered=%u reason=missing_accelerator",
           requiredDeviceName_.c_str(), deviceCount);
  return false;
#else
  requiredDeviceName_.clear();
  selectedDeviceIndex_ = -1;
  return true;
#endif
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

bool NnapiGraphBackend::findPublishedBoundaryCalibration(
    int sourceIndex, NDArray* sourceArray,
    float& admittedAbsoluteMaximum, float& scale,
    int32_t& zeroPoint) {
  if (sourceIndex < 0 || sourceArray == nullptr ||
      sourceArray->dataBuffer() == nullptr) {
    return false;
  }
  DataBuffer* const sourceBuffer = sourceArray->dataBuffer();
  std::lock_guard<std::mutex> cacheLock(cacheMtx_);
  for (auto artifactIt = compiledArtifacts_.rbegin();
       artifactIt != compiledArtifacts_.rend(); ++artifactIt) {
    auto artifact = artifactIt->lock();
    if (!artifact) continue;
    std::lock_guard<std::mutex> artifactLock(artifact->executionMutex);
    if (!artifact->valid) continue;
    for (const auto& mapping : artifact->outputMappings) {
      if (mapping.sourceIndex != sourceIndex ||
          mapping.sourceBufferIdentity != sourceBuffer ||
          mapping.boundaryTransform !=
              CompiledModel::BoundaryTransform::DEQUANTIZE_ASYMM_SIGNED ||
          !std::isfinite(mapping.calibrationAbsoluteMaximum) ||
          mapping.calibrationAbsoluteMaximum <= 0.0f ||
          !std::isfinite(mapping.quantizationScale) ||
          mapping.quantizationScale <= 0.0f) {
        continue;
      }
      admittedAbsoluteMaximum = mapping.calibrationAbsoluteMaximum;
      scale = mapping.quantizationScale;
      zeroPoint = mapping.quantizationZeroPoint;
      return true;
    }
  }
  return false;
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
  for (int slotIndex = start; slotIndex <= end; ++slotIndex) {
    if (!isQ4KQMatMul(slots[slotIndex])) continue;
    FinalizedQ4KCalibration calibration;
    std::string reason;
    if (!parseFinalizedQ4KCalibration(
            slots[slotIndex], calibration, reason)) {
      return GraphBackendCompilationReadiness::blocked(
          "slot " + std::to_string(slotIndex) + " (ggml_qmatmul): " + reason);
    }
  }
  return {};
}

// ─── Segment analysis ───────────────────────────────────────────────────────

bool NnapiGraphBackend::isSlotResolvable(NativeSlot* slots,
                                         int slotIndex) const {
  if (slots == nullptr || slotIndex < 0) return false;
  if (dsp::hasNonLegacyMatmulArithmetic(slots[slotIndex])) return false;
#if defined(SD_NNAPI_ACCELERATOR_ONLY)
  const bool exactEdgeTpu = selectedDeviceName_ == requiredDeviceName_ &&
                            selectedDeviceType_ ==
                                ANEURALNETWORKS_DEVICE_ACCELERATOR;
  if (exactEdgeTpu && !isQ4KQMatMul(slots[slotIndex]) &&
      !isEdgeTpuSignedPointwiseSlot(slots[slotIndex])) {
    return false;
  }
  if (exactEdgeTpu &&
      (isQ4KQMatMul(slots[slotIndex]) ||
       isEdgeTpuSignedPointwiseSlot(slots[slotIndex])) &&
      (apiLevel_ < 30 ||
       selectedDeviceFeatureLevel_ < ANEURALNETWORKS_FEATURE_LEVEL_4)) {
    return false;
  }
#endif
#if !defined(__ANDROID_API__) || __ANDROID_API__ < 29
  if (isQ4KQMatMul(slots[slotIndex])) {
    DSP_DIAG(BACKEND,
             "NNAPI admission rejected slot %d (%s): per-channel lowering "
             "was not compiled for Android API 29+",
             slotIndex, slots[slotIndex].ident.opName.c_str());
    return false;
  }
#endif
  const int opCode = getNnapiOpCode(slots[slotIndex].ident.opName);
  if (opCode < 0 || apiLevel_ < getMinApiLevel(slots[slotIndex].ident.opName)) {
    return false;
  }

  std::string contractReason;
  if (!validateSlotContract(slots[slotIndex], opCode, contractReason)) {
    DSP_DIAG(BACKEND, "NNAPI admission rejected slot %d (%s): %s",
             slotIndex, slots[slotIndex].ident.opName.c_str(),
             contractReason.c_str());
    return false;
  }
  return true;
}

bool NnapiGraphBackend::canResolveSlot(const GraphBackendRequest& request,
                                       NativeSlot* slots, int slotIndex) {
  (void)request;
  return isSlotResolvable(slots, slotIndex);
}

bool NnapiGraphBackend::canResolveSegment(const GraphBackendRequest& request,
                                          NativeSlot* slots, int start,
                                          int end) {
  (void)request;
  // Capability partitioning may legitimately isolate a supported operation
  // into a one-slot segment. NNAPI can lower that operation directly; requiring
  // a fused pair leaves a valid Q4_K or boundary op unresolved before lowering.
  if (start == end) {
    return isSlotResolvable(slots, start);
  }
  return canFuseSegment(slots, start, end);
}

bool NnapiGraphBackend::canFuseSegment(NativeSlot* slots, int start, int end) {
  if (end < start) return false;
  const int segmentOps = end - start + 1;
  if (segmentOps < 2) return false;
  if (segmentOps > kMaxNnapiSegmentOps) {
    DSP_DIAG(BACKEND,
             "NNAPI admission rejected seg[%d-%d]: %d ops exceeds bounded limit %d; explicit replay",
             start, end, segmentOps, kMaxNnapiSegmentOps);
    return false;
  }
  bool hasGather = false;
  for (int i = start; i <= end; i++) {
    if (!isSlotResolvable(slots, i)) return false;
    if (isQ4KQMatMul(slots[i])) {
      DSP_DIAG(BACKEND,
               "NNAPI admission rejected seg[%d-%d]: Q4_K lowering is a "
               "standalone quantized compilation unit",
               start, end);
      return false;
    }
    hasGather |= nnapiOpKey(slots[i].ident.opName) == "gather";
  }

  // A gather has value-dependent indexing and is only verified here as a
  // standalone NNAPI operation. Do not advertise a fused range containing it:
  // the vendor compiler may reject the otherwise syntactically valid graph
  // (for example, the [gather,multiply] range seen on Tensor G3). Range-level
  // admission must describe a concrete lowering contract, not just a list of
  // individually supported op codes.
  if (hasGather) {
    DSP_DIAG(BACKEND,
             "NNAPI admission rejected seg[%d-%d]: gather is a standalone "
             "compiler segment boundary",
             start, end);
    return false;
  }
  return true;
}

// ─── Operand helpers ────────────────────────────────────────────────────────

bool NnapiGraphBackend::addOperand(ANeuralNetworksModel* model, NDArray* arr,
                                    uint32_t& nextOperand,
                                    std::vector<std::unique_ptr<NDArray>>& contiguousCopies,
                                    uint32_t* outIdx) {
  uint32_t idx = nextOperand++;

  // NNAPI requires contiguous memory. If the array is a view or has
  // non-trivial strides, dup() it into a contiguous copy.
  NDArray* contiguous = arr;
  if (!isDenseCOrder(arr)) {
    auto copy = std::make_unique<NDArray>(arr->dup('c'));
    contiguous = copy.get();
    contiguousCopies.push_back(std::move(copy));
  }

  auto dt = contiguous->dataType();
  int32_t nnapiType = toNnapiOperandType(dt);
  if (nnapiType < 0) {
    if (!DataTypeUtils::isR(dt)) {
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
    // Unsupported floating type (e.g. BFLOAT16) — cast to FLOAT32.
    // This is a real value conversion, not a silent reinterpret.
    auto cast = std::make_unique<NDArray>(contiguous->cast(DataType::FLOAT32));
    contiguous = cast.get();
    contiguousCopies.push_back(std::move(cast));
    nnapiType = ANEURALNETWORKS_TENSOR_FLOAT32;
  }

  auto shape = contiguous->shapeOf();
  int rank = contiguous->rankOf();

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

uint32_t NnapiGraphBackend::addScalarOperand(ANeuralNetworksModel* model,
                                              int32_t value, uint32_t& nextOperand) {
  uint32_t idx = nextOperand++;

  ANeuralNetworksOperandType type;
  type.type = ANEURALNETWORKS_INT32;
  type.dimensionCount = 0;
  type.dimensions = nullptr;
  type.scale = 0.0f;
  type.zeroPoint = 0;

  ANeuralNetworksModel_addOperand(model, &type);
  ANeuralNetworksModel_setOperandValue(model, idx, &value, sizeof(int32_t));
  return idx;
}

uint32_t NnapiGraphBackend::addFloatOperand(ANeuralNetworksModel* model,
                                             float value, uint32_t& nextOperand) {
  uint32_t idx = nextOperand++;

  ANeuralNetworksOperandType type;
  type.type = ANEURALNETWORKS_FLOAT32;
  type.dimensionCount = 0;
  type.dimensions = nullptr;
  type.scale = 0.0f;
  type.zeroPoint = 0;

  ANeuralNetworksModel_addOperand(model, &type);
  ANeuralNetworksModel_setOperandValue(model, idx, &value, sizeof(float));
  return idx;
}

uint32_t NnapiGraphBackend::addBoolOperand(ANeuralNetworksModel* model,
                                            bool value, uint32_t& nextOperand) {
  uint32_t idx = nextOperand++;

  // NNAPI BOOL8 scalar
  ANeuralNetworksOperandType type;
  type.type = ANEURALNETWORKS_BOOL;
  type.dimensionCount = 0;
  type.dimensions = nullptr;
  type.scale = 0.0f;
  type.zeroPoint = 0;

  ANeuralNetworksModel_addOperand(model, &type);
  int8_t bval = value ? 1 : 0;
  ANeuralNetworksModel_setOperandValue(model, idx, &bval, sizeof(int8_t));
  return idx;
}

uint32_t NnapiGraphBackend::addIntVectorOperand(ANeuralNetworksModel* model,
                                                 const LongType* data, int count,
                                                 uint32_t& nextOperand,
                                                 std::vector<std::vector<int32_t>>& vectorStorage) {
  uint32_t idx = nextOperand++;

  // Convert LongType (int64) to int32 and store persistently
  vectorStorage.emplace_back(count);
  auto& vec = vectorStorage.back();
  for (int i = 0; i < count; i++) {
    vec[i] = static_cast<int32_t>(data[i]);
  }

  uint32_t dims[1] = {static_cast<uint32_t>(count)};
  ANeuralNetworksOperandType type;
  type.type = ANEURALNETWORKS_TENSOR_INT32;
  type.dimensionCount = 1;
  type.dimensions = dims;
  type.scale = 0.0f;
  type.zeroPoint = 0;

  ANeuralNetworksModel_addOperand(model, &type);
  ANeuralNetworksModel_setOperandValue(model, idx, vec.data(),
                                        count * sizeof(int32_t));
  return idx;
}

uint32_t NnapiGraphBackend::addShapeOperand(ANeuralNetworksModel* model, NDArray* arr,
                                             uint32_t& nextOperand,
                                             std::vector<std::vector<int32_t>>& vectorStorage) {
  int rank = arr->rankOf();
  auto shape = arr->shapeOf();

  vectorStorage.emplace_back(rank);
  auto& vec = vectorStorage.back();
  for (int d = 0; d < rank; d++) {
    vec[d] = static_cast<int32_t>(shape[d]);
  }

  uint32_t idx = nextOperand++;
  uint32_t dims[1] = {static_cast<uint32_t>(rank)};

  ANeuralNetworksOperandType type;
  type.type = ANEURALNETWORKS_TENSOR_INT32;
  type.dimensionCount = 1;
  type.dimensions = dims;
  type.scale = 0.0f;
  type.zeroPoint = 0;

  ANeuralNetworksModel_addOperand(model, &type);
  ANeuralNetworksModel_setOperandValue(model, idx, vec.data(),
                                        rank * sizeof(int32_t));
  return idx;
}

// ─── Implicit parameter injection ───────────────────────────────────────────
//
// Each NNAPI op has a fixed signature. The nd4j slot only provides the data
// tensor operands via inputSourceIndices. NNAPI also requires scalar/tensor
// parameters (padding mode, strides, axes, etc.) that come from iArgs/tArgs/bArgs.
// This function injects those extra operands.

bool NnapiGraphBackend::addImplicitParams(ANeuralNetworksModel* model, NativeSlot& slot,
                                           int nnapiOp, std::vector<uint32_t>& inputOperands,
                                           uint32_t& nextOperand,
                                           NDArray** externalInputs, int numExternalInputs,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           std::vector<std::vector<int32_t>>& vectorStorage) {
  // ── Binary arithmetic: ADD, SUB, MUL, DIV need fused activation code ──
  if (nnapiOp == ANEURALNETWORKS_ADD || nnapiOp == ANEURALNETWORKS_SUB ||
      nnapiOp == ANEURALNETWORKS_MUL || nnapiOp == ANEURALNETWORKS_DIV) {
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── Softmax: beta must match the input tensor type — FLOAT16 for FLOAT16
  // inputs, FLOAT32 otherwise. The admission contract rejects softmax slots
  // carrying any tArgs (nd4j softmax has no beta parameter), so beta is
  // always the neutral 1.0. ──
  if (nnapiOp == ANEURALNETWORKS_SOFTMAX) {
    NDArray* softmaxInput = nullptr;
    if (slot.wiring.numInputs > 0 && slot.wiring.inputSourceIndices != nullptr) {
      const int srcIdx = slot.wiring.inputSourceIndices[0];
      if (srcIdx < 0) {
        const int extIdx = -(srcIdx + 1);
        if (extIdx < numExternalInputs && externalInputs != nullptr) {
          softmaxInput = externalInputs[extIdx];
        }
      } else if (srcIdx < totalOutputSlots && outputSlots != nullptr) {
        softmaxInput = outputSlots[srcIdx];
      }
    }
    if (softmaxInput != nullptr && softmaxInput->dataType() == DataType::HALF) {
      // NNAPI requires the beta scalar to be FLOAT16 when the input is
      // FLOAT16. A FLOAT32 beta on a FLOAT16 input is a model-contract
      // violation that vendors may reject or misinterpret.
      const uint32_t betaIdx = nextOperand++;
      ANeuralNetworksOperandType type;
      type.type = ANEURALNETWORKS_FLOAT16;
      type.dimensionCount = 0;
      type.dimensions = nullptr;
      type.scale = 0.0f;
      type.zeroPoint = 0;
      ANeuralNetworksModel_addOperand(model, &type);
      const float16 beta16(1.0f);
      ANeuralNetworksModel_setOperandValue(model, betaIdx, &beta16, sizeof(beta16));
      inputOperands.push_back(betaIdx);
    } else {
      inputOperands.push_back(addFloatOperand(model, 1.0f, nextOperand));
    }
    return true;
  }

  // ── Fully connected: needs fused activation code ──
  if (nnapiOp == ANEURALNETWORKS_FULLY_CONNECTED) {
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── Concatenation: needs axis ──
  if (nnapiOp == ANEURALNETWORKS_CONCATENATION) {
    int axis = 0;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) axis = static_cast<int>(slot.args.iArgs[0]);
    inputOperands.push_back(addScalarOperand(model, axis, nextOperand));
    return true;
  }

  // ── CONV_2D: input, filter, bias, padLeft, padRight, padTop, padBottom,
  //             strideW, strideH, activation
  // nd4j conv2d iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, ...]
  if (nnapiOp == ANEURALNETWORKS_CONV_2D) {
    int pH = 0, pW = 0, sH = 1, sW = 1;
    if (slot.args.numIArgs >= 6 && slot.args.iArgs) {
      sH = static_cast<int>(slot.args.iArgs[2]);
      sW = static_cast<int>(slot.args.iArgs[3]);
      pH = static_cast<int>(slot.args.iArgs[4]);
      pW = static_cast<int>(slot.args.iArgs[5]);
    }
    // NNAPI explicit padding: padLeft, padRight, padTop, padBottom
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));      // padLeft
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));      // padRight
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));      // padTop
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));      // padBottom
    inputOperands.push_back(addScalarOperand(model, sW, nextOperand));      // strideW
    inputOperands.push_back(addScalarOperand(model, sH, nextOperand));      // strideH
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── DEPTHWISE_CONV_2D: same as CONV_2D + depth_multiplier ──
  if (nnapiOp == ANEURALNETWORKS_DEPTHWISE_CONV_2D) {
    int pH = 0, pW = 0, sH = 1, sW = 1, dm = 1;
    if (slot.args.numIArgs >= 6 && slot.args.iArgs) {
      sH = static_cast<int>(slot.args.iArgs[2]);
      sW = static_cast<int>(slot.args.iArgs[3]);
      pH = static_cast<int>(slot.args.iArgs[4]);
      pW = static_cast<int>(slot.args.iArgs[5]);
    }
    if (slot.args.numIArgs >= 9 && slot.args.iArgs) {
      dm = static_cast<int>(slot.args.iArgs[8]);
      if (dm < 1) dm = 1;
    }
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, dm, nextOperand));
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── TRANSPOSE_CONV_2D: padding, strideW, strideH, activation ──
  if (nnapiOp == ANEURALNETWORKS_TRANSPOSE_CONV_2D) {
    int pH = 0, pW = 0, sH = 1, sW = 1;
    if (slot.args.numIArgs >= 6 && slot.args.iArgs) {
      sH = static_cast<int>(slot.args.iArgs[2]);
      sW = static_cast<int>(slot.args.iArgs[3]);
      pH = static_cast<int>(slot.args.iArgs[4]);
      pW = static_cast<int>(slot.args.iArgs[5]);
    }
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── AVERAGE_POOL_2D / MAX_POOL_2D:
  //    padLeft, padRight, padTop, padBottom, strideW, strideH,
  //    filterW, filterH, activation
  // nd4j pooling iArgs: [kH, kW, sH, sW, pH, pW, dH, dW, paddingMode, ...]
  if (nnapiOp == ANEURALNETWORKS_AVERAGE_POOL_2D ||
      nnapiOp == ANEURALNETWORKS_MAX_POOL_2D) {
    int kH = 1, kW = 1, sH = 1, sW = 1, pH = 0, pW = 0;
    if (slot.args.numIArgs >= 6 && slot.args.iArgs) {
      kH = static_cast<int>(slot.args.iArgs[0]);
      kW = static_cast<int>(slot.args.iArgs[1]);
      sH = static_cast<int>(slot.args.iArgs[2]);
      sW = static_cast<int>(slot.args.iArgs[3]);
      pH = static_cast<int>(slot.args.iArgs[4]);
      pW = static_cast<int>(slot.args.iArgs[5]);
    }
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, pH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, sH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, kW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, kH, nextOperand));
    inputOperands.push_back(addScalarOperand(model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
    return true;
  }

  // ── RESHAPE: needs new shape as a 1D INT32 tensor ──
  if (nnapiOp == ANEURALNETWORKS_RESHAPE) {
    // The target shape comes from iArgs or from the output array's actual shape
    if (slot.args.numIArgs > 0 && slot.args.iArgs) {
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, slot.args.numIArgs, nextOperand, vectorStorage));
    } else {
      // Infer from output shape
      int outIdx = slot.wiring.outputSlotIndices[0];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots && outputSlots[outIdx]) {
        inputOperands.push_back(
            addShapeOperand(model, outputSlots[outIdx], nextOperand, vectorStorage));
      } else {
        return false;
      }
    }
    return true;
  }

  // ── TRANSPOSE: needs perm tensor ──
  if (nnapiOp == ANEURALNETWORKS_TRANSPOSE) {
    if (slot.args.numIArgs > 0 && slot.args.iArgs) {
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, slot.args.numIArgs, nextOperand, vectorStorage));
    }
    // If no iArgs, NNAPI reverses dimensions by default (no perm operand needed)
    return true;
  }

  // ── GATHER: NNAPI order is [input, axis, indices]. SameDiff
  // exposes its data inputs as [input, indices], so the scalar axis must be
  // inserted between them rather than appended after the indices tensor.
  if (nnapiOp == ANEURALNETWORKS_GATHER) {
    if (inputOperands.size() != 2) return false;
    int axis = 0;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) axis = static_cast<int>(slot.args.iArgs[0]);
    const uint32_t indicesOperand = inputOperands[1];
    inputOperands.resize(1);
    inputOperands.push_back(addScalarOperand(model, axis, nextOperand));
    inputOperands.push_back(indicesOperand);
    return true;
  }

  // ── SQUEEZE: needs axes as 1D tensor (optional) ──
  if (nnapiOp == ANEURALNETWORKS_SQUEEZE) {
    if (slot.args.numIArgs > 0 && slot.args.iArgs) {
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, slot.args.numIArgs, nextOperand, vectorStorage));
    }
    // If no iArgs, NNAPI squeezes all size-1 dimensions
    return true;
  }

  // ── EXPAND_DIMS: needs axis scalar ──
  if (nnapiOp == ANEURALNETWORKS_EXPAND_DIMS) {
    int axis = 0;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) axis = static_cast<int>(slot.args.iArgs[0]);
    inputOperands.push_back(addScalarOperand(model, axis, nextOperand));
    return true;
  }

  // ── MEAN / REDUCE_*: needs axes tensor + keepDims bool ──
  if (nnapiOp == ANEURALNETWORKS_MEAN ||
      nnapiOp == ANEURALNETWORKS_REDUCE_SUM ||
      nnapiOp == ANEURALNETWORKS_REDUCE_MAX ||
      nnapiOp == ANEURALNETWORKS_REDUCE_MIN ||
      nnapiOp == ANEURALNETWORKS_REDUCE_PROD ||
      nnapiOp == ANEURALNETWORKS_REDUCE_ANY ||
      nnapiOp == ANEURALNETWORKS_REDUCE_ALL) {
    // iArgs = axes to reduce along
    if (slot.args.numIArgs > 0 && slot.args.iArgs) {
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, slot.args.numIArgs, nextOperand, vectorStorage));
    } else {
      // Reduce all — pass empty axes (NNAPI reduces all dims)
      vectorStorage.emplace_back();
      uint32_t aidx = nextOperand++;
      uint32_t dims[1] = {0};
      ANeuralNetworksOperandType type;
      type.type = ANEURALNETWORKS_TENSOR_INT32;
      type.dimensionCount = 1;
      type.dimensions = dims;
      type.scale = 0.0f;
      type.zeroPoint = 0;
      ANeuralNetworksModel_addOperand(model, &type);
      inputOperands.push_back(aidx);
    }
    // keep_dims: NNAPI MEAN requires an INT32 scalar, while REDUCE_* require
    // a BOOL scalar. Emitting BOOL for MEAN violates the model contract and
    // leaves acceptance up to driver leniency.
    bool keepDims = false;
    if (slot.args.numBArgs > 0 && slot.args.bArgs) keepDims = slot.args.bArgs[0];
    if (nnapiOp == ANEURALNETWORKS_MEAN) {
      inputOperands.push_back(addScalarOperand(model, keepDims ? 1 : 0, nextOperand));
    } else {
      inputOperands.push_back(addBoolOperand(model, keepDims, nextOperand));
    }
    return true;
  }

  // ── ARGMAX / ARGMIN: needs axis scalar ──
  if (nnapiOp == ANEURALNETWORKS_ARGMAX || nnapiOp == ANEURALNETWORKS_ARGMIN) {
    int axis = 0;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) axis = static_cast<int>(slot.args.iArgs[0]);
    inputOperands.push_back(addScalarOperand(model, axis, nextOperand));
    return true;
  }

  // ── SPLIT: needs axis scalar, numSplits scalar ──
  if (nnapiOp == ANEURALNETWORKS_SPLIT) {
    int axis = 0;
    int numSplits = slot.wiring.numOutputs;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) axis = static_cast<int>(slot.args.iArgs[0]);
    if (slot.args.numIArgs > 1 && slot.args.iArgs) numSplits = static_cast<int>(slot.args.iArgs[1]);
    inputOperands.push_back(addScalarOperand(model, axis, nextOperand));
    inputOperands.push_back(addScalarOperand(model, numSplits, nextOperand));
    return true;
  }

  // ── PAD: needs paddings 2D tensor ──
  if (nnapiOp == ANEURALNETWORKS_PAD) {
    // iArgs = [pad_before_d0, pad_after_d0, pad_before_d1, pad_after_d1, ...]
    if (slot.args.numIArgs >= 2 && slot.args.iArgs) {
      int rank = slot.args.numIArgs / 2;
      vectorStorage.emplace_back(rank * 2);
      auto& vec = vectorStorage.back();
      for (int i = 0; i < rank * 2; i++) {
        vec[i] = static_cast<int32_t>(slot.args.iArgs[i]);
      }

      uint32_t pidx = nextOperand++;
      uint32_t dims[2] = {static_cast<uint32_t>(rank), 2};
      ANeuralNetworksOperandType type;
      type.type = ANEURALNETWORKS_TENSOR_INT32;
      type.dimensionCount = 2;
      type.dimensions = dims;
      type.scale = 0.0f;
      type.zeroPoint = 0;
      ANeuralNetworksModel_addOperand(model, &type);
      ANeuralNetworksModel_setOperandValue(model, pidx, vec.data(),
                                            rank * 2 * sizeof(int32_t));
      inputOperands.push_back(pidx);
    } else {
      return false;
    }
    return true;
  }

  // ── TILE: needs multiples tensor ──
  if (nnapiOp == ANEURALNETWORKS_TILE) {
    if (slot.args.numIArgs > 0 && slot.args.iArgs) {
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, slot.args.numIArgs, nextOperand, vectorStorage));
    } else {
      return false;
    }
    return true;
  }

  // ── STRIDED_SLICE: needs begin, end, strides tensors + masks ──
  if (nnapiOp == ANEURALNETWORKS_STRIDED_SLICE) {
    // nd4j strided_slice iArgs: [begin_d0..., end_d0..., strides_d0..., begin_mask, end_mask, ...]
    // We need to figure out the rank from the arrays
    int rank = 0;
    if (slot.args.numIArgs >= 3) {
      // Guess rank = numIArgs / 3 if no masks, or (numIArgs - extra) / 3
      // Safer: use iArgs count. Common layout: 3*rank values + optional masks
      // Try: if numIArgs >= 7 (rank=1: 3 + 4 masks, or rank=2: 6 + 1 mask)
      // The safest heuristic: subtract known scalar suffixes
      int numMasks = 0;
      if (slot.args.numIArgs > 3) {
        // StridedSlice has begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask
        // 5 mask scalars at the end
        if (slot.args.numIArgs > 5) {
          rank = (slot.args.numIArgs - 5) / 3;
          if (rank < 1) rank = 1;
          numMasks = 5;
        } else {
          rank = slot.args.numIArgs / 3;
        }
      } else {
        rank = 1;
      }

      if (rank > 0 && slot.args.numIArgs >= rank * 3) {
        inputOperands.push_back(
            addIntVectorOperand(model, slot.args.iArgs, rank, nextOperand, vectorStorage));
        inputOperands.push_back(
            addIntVectorOperand(model, slot.args.iArgs + rank, rank, nextOperand, vectorStorage));
        inputOperands.push_back(
            addIntVectorOperand(model, slot.args.iArgs + 2 * rank, rank, nextOperand, vectorStorage));

        int beginMask = 0, endMask = 0, shrinkAxisMask = 0;
        int base = 3 * rank;
        if (slot.args.numIArgs > base) beginMask = static_cast<int>(slot.args.iArgs[base]);
        if (slot.args.numIArgs > base + 1) endMask = static_cast<int>(slot.args.iArgs[base + 1]);
        if (slot.args.numIArgs > base + 4) shrinkAxisMask = static_cast<int>(slot.args.iArgs[base + 4]);

        inputOperands.push_back(addScalarOperand(model, beginMask, nextOperand));
        inputOperands.push_back(addScalarOperand(model, endMask, nextOperand));
        inputOperands.push_back(addScalarOperand(model, shrinkAxisMask, nextOperand));
        return true;
      }
    }
    return false;
  }

  // ── LOCAL_RESPONSE_NORMALIZATION: radius, bias, alpha, beta, axis ──
  if (nnapiOp == ANEURALNETWORKS_LOCAL_RESPONSE_NORMALIZATION) {
    int radius = 5;
    float bias = 1.0f, alpha = 1.0f, beta = 0.5f;
    if (slot.args.numIArgs >= 1 && slot.args.iArgs) radius = static_cast<int>(slot.args.iArgs[0]);
    if (slot.args.numTArgs >= 1 && slot.args.tArgs) bias = static_cast<float>(slot.args.tArgs[0]);
    if (slot.args.numTArgs >= 2 && slot.args.tArgs) alpha = static_cast<float>(slot.args.tArgs[1]);
    if (slot.args.numTArgs >= 3 && slot.args.tArgs) beta = static_cast<float>(slot.args.tArgs[2]);
    inputOperands.push_back(addScalarOperand(model, radius, nextOperand));
    inputOperands.push_back(addFloatOperand(model, bias, nextOperand));
    inputOperands.push_back(addFloatOperand(model, alpha, nextOperand));
    inputOperands.push_back(addFloatOperand(model, beta, nextOperand));
    return true;
  }

  // ── BATCH_MATMUL: adjX, adjY booleans ──
  if (nnapiOp == ANEURALNETWORKS_BATCH_MATMUL) {
    bool adjX = false, adjY = false;
    if (slot.args.numBArgs >= 1 && slot.args.bArgs) adjX = slot.args.bArgs[0];
    if (slot.args.numBArgs >= 2 && slot.args.bArgs) adjY = slot.args.bArgs[1];
    inputOperands.push_back(addBoolOperand(model, adjX, nextOperand));
    inputOperands.push_back(addBoolOperand(model, adjY, nextOperand));
    return true;
  }

  // ── RESIZE_BILINEAR / RESIZE_NEAREST_NEIGHBOR: output width, height ──
  if (nnapiOp == ANEURALNETWORKS_RESIZE_BILINEAR ||
      nnapiOp == ANEURALNETWORKS_RESIZE_NEAREST_NEIGHBOR) {
    int newH = 0, newW = 0;
    if (slot.args.numIArgs >= 2 && slot.args.iArgs) {
      newH = static_cast<int>(slot.args.iArgs[0]);
      newW = static_cast<int>(slot.args.iArgs[1]);
    } else {
      // Infer from output shape (NHWC: [N, H, W, C])
      int outIdx = slot.wiring.outputSlotIndices[0];
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots && outputSlots[outIdx]) {
        auto* out = outputSlots[outIdx];
        if (out->rankOf() >= 3) {
          newH = static_cast<int>(out->shapeOf()[1]);
          newW = static_cast<int>(out->shapeOf()[2]);
        }
      }
    }
    if (newH <= 0 || newW <= 0) return false;
    inputOperands.push_back(addScalarOperand(model, newW, nextOperand));
    inputOperands.push_back(addScalarOperand(model, newH, nextOperand));
    return true;
  }

  // ── SPACE_TO_BATCH_ND / BATCH_TO_SPACE_ND: block_shape + paddings/crop ──
  if (nnapiOp == ANEURALNETWORKS_SPACE_TO_BATCH_ND ||
      nnapiOp == ANEURALNETWORKS_BATCH_TO_SPACE_ND) {
    // iArgs layout: [block_d0, block_d1, ..., pad/crop values...]
    // Typically rank-2 spatial: block_shape=[bH, bW], paddings=[[pH0,pH1],[pW0,pW1]]
    if (slot.args.numIArgs >= 2 && slot.args.iArgs) {
      int spatialRank = 2;
      inputOperands.push_back(
          addIntVectorOperand(model, slot.args.iArgs, spatialRank, nextOperand, vectorStorage));

      if (slot.args.numIArgs >= 2 + spatialRank * 2) {
        // Paddings/crops as 2D tensor
        vectorStorage.emplace_back(spatialRank * 2);
        auto& vec = vectorStorage.back();
        for (int i = 0; i < spatialRank * 2; i++) {
          vec[i] = static_cast<int32_t>(slot.args.iArgs[spatialRank + i]);
        }
        uint32_t pidx = nextOperand++;
        uint32_t dims[2] = {static_cast<uint32_t>(spatialRank), 2};
        ANeuralNetworksOperandType type;
        type.type = ANEURALNETWORKS_TENSOR_INT32;
        type.dimensionCount = 2;
        type.dimensions = dims;
        type.scale = 0.0f;
        type.zeroPoint = 0;
        ANeuralNetworksModel_addOperand(model, &type);
        ANeuralNetworksModel_setOperandValue(model, pidx, vec.data(),
                                              spatialRank * 2 * sizeof(int32_t));
        inputOperands.push_back(pidx);
      }
      return true;
    }
    return false;
  }

  // ── SPACE_TO_DEPTH / DEPTH_TO_SPACE: block_size ──
  if (nnapiOp == ANEURALNETWORKS_SPACE_TO_DEPTH ||
      nnapiOp == ANEURALNETWORKS_DEPTH_TO_SPACE) {
    int blockSize = 2;
    if (slot.args.numIArgs > 0 && slot.args.iArgs) blockSize = static_cast<int>(slot.args.iArgs[0]);
    inputOperands.push_back(addScalarOperand(model, blockSize, nextOperand));
    return true;
  }

  // ── CAST: needs output type operand ──
  if (nnapiOp == ANEURALNETWORKS_CAST) {
    // NNAPI CAST infers output type from the output operand type — no extra param needed
    return true;
  }

  // ── Ops that need no extra params ──
  // Unary: ABS, EXP, LOG, NEG, SQRT, RSQRT, SIN, FLOOR, RELU, RELU6, LOGISTIC, TANH
  // Binary: MAXIMUM, MINIMUM, POW
  // Comparison: LESS, LESS_EQUAL, GREATER, GREATER_EQUAL, EQUAL, NOT_EQUAL
  // Logical: LOGICAL_AND, LOGICAL_OR, LOGICAL_NOT
  // Select: SELECT
  // Data: TILE (handled above), EXPAND_DIMS (handled above)
  return true;
}

// ─── Model building ─────────────────────────────────────────────────────────

bool NnapiGraphBackend::buildModel(ANeuralNetworksModel* model, CompiledModel& compiled,
                                    NativeSlot* slots, int startSlot, int endSlot,
                                    NDArray** externalInputs, int numExternalInputs,
                                    NDArray** outputSlots, int totalOutputSlots,
                                    int totalSlots,
                                    const int* requestedOutputSlotIndices,
                                    int numRequestedOutputs,
                                    std::vector<int>& operationSourceSlots) {
  uint32_t nextOperand = 0;
  operationSourceSlots.clear();

  // Persistent storage for vector operand data (must outlive ANeuralNetworksModel_finish)
  std::vector<std::vector<int32_t>> vectorStorage;
  // Persistent storage for contiguous copies of non-contiguous arrays
  std::vector<std::unique_ptr<NDArray>> contiguousCopies;

  // Track which source indices map to which NNAPI operands
  std::unordered_map<int, uint32_t> sourceToOperand;

  // Q4_K lowering is deliberately standalone. This keeps quantized
  // boundaries explicit and prevents a neighboring float op from accidentally
  // consuming an INT8-only internal value.
  const PublishedBoundaryLookup publishedBoundaryLookup =
      [this](int sourceIndex, NDArray* sourceArray, float& admittedMaximum,
             float& scale, int32_t& zeroPoint) {
        return findPublishedBoundaryCalibration(
            sourceIndex, sourceArray, admittedMaximum, scale, zeroPoint);
      };
  std::unordered_map<int, Q4KLoweringContract> q4KContracts;
  std::unordered_map<int, size_t> q4KArtifactIndices;
  compiled.q4kConstants.reserve(static_cast<size_t>(endSlot - startSlot + 1));
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    if (!isQ4KQMatMul(slots[slotIndex])) continue;
    if (startSlot != endSlot) {
      DSP_DIAG(FALLBACK,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d seg[%d-%d] "
               "reason=non_standalone_segment",
               slotIndex, startSlot, endSlot);
      return false;
    }
#if defined(SD_NNAPI_ACCELERATOR_ONLY)
    if (selectedDeviceFeatureLevel_ < ANEURALNETWORKS_FEATURE_LEVEL_4) {
      DSP_DIAG(FALLBACK,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d device=%s "
               "feature_level=%lld required=%d",
               slotIndex, selectedDeviceName_.c_str(),
               static_cast<long long>(selectedDeviceFeatureLevel_),
               ANEURALNETWORKS_FEATURE_LEVEL_4);
      return false;
    }
#endif

    Q4KLoweringContract contract;
    std::string reason;
    if (!resolveQ4KLoweringContract(
            slots[slotIndex], slotIndex, externalInputs, numExternalInputs,
            outputSlots, totalOutputSlots, publishedBoundaryLookup, contract,
            reason)) {
      DSP_DIAG(FALLBACK,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d reason=%s",
               slotIndex, reason.c_str());
      return false;
    }
    ConvertedQ4KWeights converted;
    if (!convertQ4KWeights(contract, converted, reason)) {
      DSP_DIAG(FALLBACK,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d reason=%s",
               slotIndex, reason.c_str());
      return false;
    }

    CompiledModel::QuantizedQ4KConstant artifact;
    artifact.slotIndex = slotIndex;
    artifact.sourceIndex = contract.packedWeightSourceIndex;
    artifact.outputChannels = contract.outputChannels;
    artifact.inputChannels = contract.inputChannels;
    artifact.activationScale = contract.activationScale;
    artifact.outputScale = contract.outputScale;
    artifact.filter = std::move(converted.filter);
    artifact.perChannelScales = std::move(converted.perChannelScales);
    artifact.perChannelBiasScales =
        std::move(converted.perChannelBiasScales);
    artifact.zeroBias = std::move(converted.zeroBias);
    artifact.packedWeightDigest = contract.packedWeightDigest;
    artifact.loweringDigest = converted.loweringDigest;
    const size_t artifactIndex = compiled.q4kConstants.size();
    compiled.q4kConstants.push_back(std::move(artifact));
    q4KArtifactIndices.emplace(slotIndex, artifactIndex);
    q4KContracts.emplace(slotIndex, std::move(contract));

    const auto& stored = compiled.q4kConstants.back();
    compiled.sourceWeightIdentity = stored.packedWeightDigest;
    compiled.sourceLoweringIdentity =
        q4KContracts.at(slotIndex).sourceLoweringIdentity;
    StableDigest256 cacheIdentity;
    cacheIdentity.mixString(kTensorG3Q4LoweringAbi);
    cacheIdentity.mixString(stored.loweringDigest);
    cacheIdentity.mixString(selectedDeviceName_);
    cacheIdentity.mixString(selectedDeviceVersion_);
    cacheIdentity.mixValue(selectedDeviceFeatureLevel_);
    compiled.loweringCacheIdentity = cacheIdentity.hex();
    compiled.backendCacheAbi = kTensorG3Q4LoweringAbi;
    DSP_DIAG(
        COMPILE,
        "NNAPI_Q4K_LOWERING_COMMITTED slot=%d source=%d N=%lld K=%lld "
        "activation_absmax=%.8g output_absmax=%.8g "
        "activation_scale=%.8g output_scale=%.8g filter_bytes=%zu "
        "channels=%zu packed_digest=%s lowering_digest=%s cache_identity=%s",
        slotIndex, stored.sourceIndex,
        static_cast<long long>(stored.outputChannels),
        static_cast<long long>(stored.inputChannels),
        q4KContracts.at(slotIndex).activationAbsoluteMaximum,
        q4KContracts.at(slotIndex).outputAbsoluteMaximum,
        stored.activationScale, stored.outputScale, stored.filter.size(),
        stored.perChannelScales.size(),
        stored.packedWeightDigest.c_str(), stored.loweringDigest.c_str(),
        compiled.loweringCacheIdentity.c_str());
  }

  SignedPointwiseLoweringContract signedPointwiseContract;
  const bool exactEdgeTpu = selectedDeviceName_ == requiredDeviceName_ &&
                            selectedDeviceType_ ==
                                ANEURALNETWORKS_DEVICE_ACCELERATOR;
  const bool signedPointwise =
      exactEdgeTpu && selectedDeviceFeatureLevel_ >=
                          ANEURALNETWORKS_FEATURE_LEVEL_4 &&
      isSignedPointwiseSegment(slots, startSlot, endSlot);
  if (signedPointwise) {
    std::string reason;
    if (!resolveSignedPointwiseLoweringContract(
            slots, startSlot, endSlot, externalInputs, numExternalInputs,
            outputSlots, totalOutputSlots, publishedBoundaryLookup,
            signedPointwiseContract, reason)) {
      DSP_DIAG(FALLBACK,
               "NNAPI_SIGNED_POINTWISE_LOWERING_REJECTED seg[%d-%d] reason=%s",
               startSlot, endSlot, reason.c_str());
      return false;
    }
    compiled.sourceLoweringIdentity =
        signedPointwiseContract.loweringIdentity;
    StableDigest256 cacheIdentity;
    cacheIdentity.mixString(kTensorG3SignedPointwiseLoweringAbi);
    cacheIdentity.mixString(compiled.sourceLoweringIdentity);
    cacheIdentity.mixString(selectedDeviceName_);
    cacheIdentity.mixString(selectedDeviceVersion_);
    cacheIdentity.mixValue(selectedDeviceFeatureLevel_);
    compiled.loweringCacheIdentity = cacheIdentity.hex();
    compiled.backendCacheAbi = kTensorG3SignedPointwiseLoweringAbi;
    DSP_DIAG(COMPILE,
             "NNAPI_SIGNED_POINTWISE_LOWERING_COMMITTED seg[%d-%d] "
             "operands=%zu identity=%s cache_identity=%s",
             startSlot, endSlot, signedPointwiseContract.operands.size(),
             compiled.sourceLoweringIdentity.c_str(),
             compiled.loweringCacheIdentity.c_str());
  }
  if (compiled.backendCacheAbi.empty()) {
    compiled.backendCacheAbi = kDirectNnapiLoweringAbi;
  }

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
      slots, startSlot, endSlot, totalSlots,
      requestedOutputSlotIndices, numRequestedOutputs);

  // Resolve a wiring source index to its NDArray (external input or output
  // slot). Shared by operand construction and shape-contract validation.
  auto resolveSourceArray = [&](int srcIdx) -> NDArray* {
    if (srcIdx < 0) {
      int extIdx = -(srcIdx + 1);
      if (extIdx < numExternalInputs && externalInputs) return externalInputs[extIdx];
      return nullptr;
    }
    if (srcIdx < totalOutputSlots && outputSlots) return outputSlots[srcIdx];
    return nullptr;
  };

  auto bindingDataType = [&](DataType sourceType) -> DataType {
    if (isNnapiSupportedType(sourceType)) return sourceType;
    return DataTypeUtils::isR(sourceType) ? DataType::FLOAT32 : DataType::UNKNOWN;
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

  std::unordered_map<int, EmbeddingLookupContract> embeddingContracts;
  std::unordered_set<int> embeddingLookupSources;
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    if (getNnapiOpCode(slots[slotIndex].ident.opName) !=
            ANEURALNETWORKS_GATHER ||
        slots[slotIndex].wiring.numInputs != 2 ||
        slots[slotIndex].wiring.numOutputs != 1) {
      continue;
    }
    const int axis =
        slots[slotIndex].args.numIArgs > 0 && slots[slotIndex].args.iArgs != nullptr
            ? static_cast<int>(slots[slotIndex].args.iArgs[0])
            : 0;
    NDArray* values = resolveSourceArray(
        slots[slotIndex].wiring.inputSourceIndices[0]);
    NDArray* lookups = resolveSourceArray(
        slots[slotIndex].wiring.inputSourceIndices[1]);
    NDArray* output = resolveSourceArray(
        slots[slotIndex].wiring.outputSlotIndices[0]);
    const auto contract =
        getEmbeddingLookupContract(values, lookups, output, axis);
    if (contract.valid) {
      embeddingContracts.emplace(slotIndex, contract);
      embeddingLookupSources.insert(
          slots[slotIndex].wiring.inputSourceIndices[1]);
    }
  }

  // Phase 1: Add input operands (external inputs + pre-segment intermediates)
  for (int i = startSlot; i <= endSlot; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (sourceToOperand.count(srcIdx)) continue;

      const auto q4KContractIt = q4KContracts.find(i);
      if (q4KContractIt != q4KContracts.end()) {
        const auto& contract = q4KContractIt->second;
        if (srcIdx == contract.packedWeightSourceIndex) {
          // The packed Q4_K source is converted into a backend-owned NNAPI
          // constant and is intentionally absent from model input mappings.
          continue;
        }
        if (srcIdx != contract.activationSourceIndex) {
          DSP_DIAG(COMPILE,
                   "NNAPI_Q4K_LOWERING_REJECTED slot=%d source=%d "
                   "reason=unexpected_input_source",
                   i, srcIdx);
          return false;
        }
        uint32_t operand = 0;
        if (!addRawOperandDescriptor(
                ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,
                contract.nnapiInputDimensions,
                contract.activationScale, 0, &operand)) {
          DSP_DIAG(COMPILE,
                   "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                   "reason=input_operand_declaration",
                   i);
          return false;
        }
        std::vector<LongType> frameworkDimensions(
            static_cast<size_t>(contract.activations->rankOf()));
        for (int dimension = 0; dimension < contract.activations->rankOf();
             ++dimension) {
          frameworkDimensions[static_cast<size_t>(dimension)] =
              contract.activations->sizeAt(dimension);
        }
        sourceToOperand[srcIdx] = operand;
        compiled.inputMappings.push_back(
            {srcIdx, operand, false, contract.activations->dataType(),
             DataType::INT8, std::move(frameworkDimensions),
             CompiledModel::BoundaryTransform::QUANTIZE_ASYMM_SIGNED,
             contract.activationScale, 0,
             contract.activationAbsoluteMaximum});
        continue;
      }

      if (signedPointwise) {
        const bool isExternal = srcIdx < 0;
        const bool isPreSegment =
            !isExternal && !segmentOutputs.count(srcIdx);
        if (!isExternal && !isPreSegment) continue;
        const auto contractIt =
            signedPointwiseContract.operands.find(srcIdx);
        if (contractIt == signedPointwiseContract.operands.end()) {
          DSP_DIAG(COMPILE,
                   "NNAPI_SIGNED_POINTWISE_LOWERING_REJECTED seg[%d-%d] "
                   "source=%d reason=missing_input_contract",
                   startSlot, endSlot, srcIdx);
          return false;
        }
        const auto& operandContract = contractIt->second;
        uint32_t operand = 0;
        if (!addRawOperandDescriptor(
                ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,
                operandContract.nnapiDimensions, operandContract.scale,
                operandContract.zeroPoint, &operand)) {
          DSP_DIAG(COMPILE,
                   "NNAPI_SIGNED_POINTWISE_LOWERING_REJECTED seg[%d-%d] "
                   "source=%d reason=input_operand_declaration",
                   startSlot, endSlot, srcIdx);
          return false;
        }
        sourceToOperand[srcIdx] = operand;
        compiled.inputMappings.push_back(
            {srcIdx, operand, false, operandContract.sourceDataType,
             DataType::INT8, operandContract.frameworkDimensions,
             CompiledModel::BoundaryTransform::QUANTIZE_ASYMM_SIGNED,
             operandContract.scale, operandContract.zeroPoint,
             operandContract.admittedAbsoluteMaximum});
        continue;
      }

      bool isExternal = (srcIdx < 0);
      bool isPreSegment = (!isExternal && !segmentOutputs.count(srcIdx));

      if (isExternal || isPreSegment) {
        NDArray* arr = resolveSourceArray(srcIdx);
        if (!arr) {
          DSP_DIAG(COMPILE, "NnapiGraphBackend: null input array for source %d at slot %d", srcIdx, i);
          return false;
        }

        const bool embeddingLookupInput = embeddingLookupSources.count(srcIdx) != 0;
        const DataType compiledDataType =
            embeddingLookupInput ? DataType::INT32 : bindingDataType(arr->dataType());
        uint32_t opIdx = 0;
        std::vector<LongType> dimensions(static_cast<size_t>(arr->rankOf()));
        for (int dimension = 0; dimension < arr->rankOf(); dimension++) {
          dimensions[static_cast<size_t>(dimension)] = arr->sizeAt(dimension);
        }
        const bool operandAdded = embeddingLookupInput
                                      ? addOperandDescriptor(compiledDataType, dimensions, &opIdx)
                                      : addOperand(model, arr, nextOperand,
                                                   contiguousCopies, &opIdx);
        if (!operandAdded) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: unsupported input operand type for "
                   "source %d at slot %d",
                   srcIdx, i);
          return false;
        }
        sourceToOperand[srcIdx] = opIdx;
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

  // Phase 2: Process each slot — add output operands and NNAPI operations
  for (int i = startSlot; i <= endSlot; i++) {
    int nnapiOp = getNnapiOpCode(slots[i].ident.opName);
    if (nnapiOp < 0) {
      DSP_DIAG(FALLBACK, "NnapiGraphBackend: unmappable op '%s' at slot %d",
                slots[i].ident.opName.c_str(), i);
      return false;
    }

    std::string contractReason;
    if (!validateSlotContract(slots[i], nnapiOp, contractReason)) {
      DSP_DIAG(FALLBACK,
               "NnapiGraphBackend: refusing unverified contract for '%s' at slot %d: %s",
               slots[i].ident.opName.c_str(), i, contractReason.c_str());
      return false;
    }

    const auto q4KContractIt = q4KContracts.find(i);
    if (q4KContractIt != q4KContracts.end()) {
      const auto artifactIndexIt = q4KArtifactIndices.find(i);
      if (artifactIndexIt == q4KArtifactIndices.end() ||
          artifactIndexIt->second >= compiled.q4kConstants.size()) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=missing_artifact_state",
                 i);
        return false;
      }
      const auto& contract = q4KContractIt->second;
      auto& artifact = compiled.q4kConstants[artifactIndexIt->second];
      const auto activationOperandIt =
          sourceToOperand.find(contract.activationSourceIndex);
      if (activationOperandIt == sourceToOperand.end()) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=missing_activation_operand",
                 i);
        return false;
      }

      uint32_t filterOperand = 0;
      const std::vector<LongType> filterDimensions = {
          contract.outputChannels, 1, 1, contract.inputChannels};
      if (!addRawOperandDescriptor(
              ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL,
              filterDimensions, 0.0f, 0, &filterOperand)) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=filter_operand_declaration",
                 i);
        return false;
      }
      ANeuralNetworksSymmPerChannelQuantParams channelParameters;
      channelParameters.channelDim = 0;
      channelParameters.scaleCount = static_cast<uint32_t>(
          artifact.perChannelScales.size());
      channelParameters.scales = artifact.perChannelScales.data();
      int result = ANEURALNETWORKS_BAD_STATE;
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
      result = ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(
          model, filterOperand, &channelParameters);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=filter_per_channel_params status=%s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }
#else
      DSP_DIAG(COMPILE,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d reason=api_below_29",
               i);
      return false;
#endif
      result = ANeuralNetworksModel_setOperandValue(
          model, filterOperand, artifact.filter.data(),
          artifact.filter.size() * sizeof(int8_t));
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=filter_constant status=%s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }

      uint32_t biasOperand = 0;
      const std::vector<LongType> biasDimensions = {contract.outputChannels};
      if (!addRawOperandDescriptor(ANEURALNETWORKS_TENSOR_INT32,
                                   biasDimensions, 0.0f, 0, &biasOperand)) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=bias_operand_declaration",
                 i);
        return false;
      }
      // NNAPI CONV_2D with a per-channel filter requires a TENSOR_INT32 bias
      // descriptor with scale 0.0. Its effective channel scales are implicitly
      // activationScale * filterScale[channel]; the per-channel setter is valid
      // only for TENSOR_QUANT8_SYMM_PER_CHANNEL and must not be applied here.
      result = ANeuralNetworksModel_setOperandValue(
          model, biasOperand, artifact.zeroBias.data(),
          artifact.zeroBias.size() * sizeof(int32_t));
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=bias_constant status=%s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }

      uint32_t outputOperand = 0;
      if (!addRawOperandDescriptor(
              ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,
              contract.nnapiOutputDimensions, contract.outputScale, 0,
              &outputOperand)) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=output_operand_declaration",
                 i);
        return false;
      }
      sourceToOperand[contract.outputSlotIndex] = outputOperand;
      if (externalOutputSet.count(contract.outputSlotIndex) == 0) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d output=%d "
                 "reason=standalone_output_not_visible",
                 i, contract.outputSlotIndex);
        return false;
      }
      std::vector<LongType> frameworkOutputDimensions(
          static_cast<size_t>(contract.output->rankOf()));
      for (int dimension = 0; dimension < contract.output->rankOf(); ++dimension) {
        frameworkOutputDimensions[static_cast<size_t>(dimension)] =
            contract.output->sizeAt(dimension);
      }
      compiled.outputMappings.push_back(
          {contract.outputSlotIndex, outputOperand, true,
           contract.outputDataType, DataType::INT8,
           std::move(frameworkOutputDimensions),
           CompiledModel::BoundaryTransform::DEQUANTIZE_ASYMM_SIGNED,
           contract.outputScale, 0, contract.outputAbsoluteMaximum,
           contract.output->dataBuffer()});

      std::vector<uint32_t> convolutionInputs = {
          activationOperandIt->second, filterOperand, biasOperand};
      convolutionInputs.push_back(addScalarOperand(model, 0, nextOperand));
      convolutionInputs.push_back(addScalarOperand(model, 0, nextOperand));
      convolutionInputs.push_back(addScalarOperand(model, 0, nextOperand));
      convolutionInputs.push_back(addScalarOperand(model, 0, nextOperand));
      convolutionInputs.push_back(addScalarOperand(model, 1, nextOperand));
      convolutionInputs.push_back(addScalarOperand(model, 1, nextOperand));
      convolutionInputs.push_back(addScalarOperand(
          model, ANEURALNETWORKS_FUSED_NONE, nextOperand));
      result = ANeuralNetworksModel_addOperation(
          model, ANEURALNETWORKS_CONV_2D,
          static_cast<uint32_t>(convolutionInputs.size()),
          convolutionInputs.data(), 1, &outputOperand);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NNAPI_Q4K_LOWERING_REJECTED slot=%d "
                 "reason=conv2d_operation status=%s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }
      operationSourceSlots.push_back(i);
      DSP_DIAG(
          COMPILE,
          "NNAPI_Q4K_EMITTED slot=%d op=CONV_2D emitted_ops=1 "
          "input_shape=[%lld,%lld,%lld,%lld] filter_shape=[%lld,1,1,%lld] "
          "output_shape=[%lld,%lld,%lld,%lld] shape_adaptation=metadata_only",
          i,
          static_cast<long long>(contract.nnapiInputDimensions[0]),
          static_cast<long long>(contract.nnapiInputDimensions[1]),
          static_cast<long long>(contract.nnapiInputDimensions[2]),
          static_cast<long long>(contract.nnapiInputDimensions[3]),
          static_cast<long long>(contract.outputChannels),
          static_cast<long long>(contract.inputChannels),
          static_cast<long long>(contract.nnapiOutputDimensions[0]),
          static_cast<long long>(contract.nnapiOutputDimensions[1]),
          static_cast<long long>(contract.nnapiOutputDimensions[2]),
          static_cast<long long>(contract.nnapiOutputDimensions[3]));
      continue;
    }

    // Collect input operand indices for this op
    std::vector<uint32_t> inputOperands;
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      auto it = sourceToOperand.find(srcIdx);
      if (it == sourceToOperand.end()) {
        DSP_DIAG(COMPILE, "NnapiGraphBackend: missing operand for source %d at slot %d input %d",
                  srcIdx, i, inp);
        return false;
      }
      inputOperands.push_back(it->second);
    }

    // Tensor G3 does not compile the general NNAPI GATHER operation. Qwen's
    // axis-0 embedding gather is equivalent to EMBEDDING_LOOKUP, but SDX supplies
    // batched INT64 token ids ([1, sequence]) while NNAPI requires one-dimensional
    // INT32 lookups. The verified contract below binds the ids as INT32 and, for
    // batched ids, emits reshape -> embedding lookup -> reshape.
    int operationOp = nnapiOp;
    const auto embeddingContractIt = embeddingContracts.find(i);
    const bool embeddingLookup = embeddingContractIt != embeddingContracts.end();
    bool batchedEmbeddingLookup = false;
    NDArray* gatherValues = nullptr;
    NDArray* gatherIndices = nullptr;
    NDArray* gatherOutput = nullptr;
    if (embeddingLookup) {
      gatherValues = resolveSourceArray(slots[i].wiring.inputSourceIndices[0]);
      gatherIndices = resolveSourceArray(slots[i].wiring.inputSourceIndices[1]);
      gatherOutput = resolveSourceArray(slots[i].wiring.outputSlotIndices[0]);
      operationOp = ANEURALNETWORKS_EMBEDDING_LOOKUP;
      std::swap(inputOperands[0], inputOperands[1]);
      const auto& contract = embeddingContractIt->second;
      batchedEmbeddingLookup = contract.flattenLookups;
      if (batchedEmbeddingLookup) {
        const LongType flattenedLookupShape[1] = {contract.lookupCount};
        const uint32_t shapeOperand = addIntVectorOperand(
            model, flattenedLookupShape, 1, nextOperand, vectorStorage);
        uint32_t flattenedLookupOperand = 0;
        if (!addOperandDescriptor(DataType::INT32, {contract.lookupCount},
                                  &flattenedLookupOperand)) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: failed to declare flattened embedding "
                   "lookups at slot %d",
                   i);
          return false;
        }
        const uint32_t reshapeInputs[2] = {inputOperands[0], shapeOperand};
        const uint32_t reshapeOutputs[1] = {flattenedLookupOperand};
        const int reshapeResult = ANeuralNetworksModel_addOperation(
            model, ANEURALNETWORKS_RESHAPE, 2, reshapeInputs, 1,
            reshapeOutputs);
        if (reshapeResult != ANEURALNETWORKS_NO_ERROR) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: failed to flatten embedding lookups at "
                   "slot %d: %s (%d)",
                   i, nnapiStatusName(reshapeResult), reshapeResult);
          return false;
        }
        operationSourceSlots.push_back(i);
        inputOperands[0] = flattenedLookupOperand;
      }
      DSP_DIAG(COMPILE,
               "NNAPI_GATHER_LOWERING slot=%d axis=0 values_rank=%d "
               "lookups_rank=%d lookups=%lld binding=INT32 flatten=%d "
               "lowered=EMBEDDING_LOOKUP",
               i, gatherValues->rankOf(), gatherIndices->rankOf(),
               static_cast<long long>(contract.lookupCount),
               batchedEmbeddingLookup ? 1 : 0);
    }

    // NNAPI FULLY_CONNECTED computes input @ weights^T with weights of shape
    // [num_units, input_size]. nd4j xw_plus_b computes x @ w + b with w of
    // shape [input, output]. Feeding w directly would silently compute the
    // transposed product, so insert an NNAPI TRANSPOSE on the weight operand
    // and hand the fully-connected op w^T instead.
    if (nnapiOp == ANEURALNETWORKS_FULLY_CONNECTED) {
      if (inputOperands.size() != 3) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: fully-connected lowering requires 3 data inputs at slot %d",
                 i);
        return false;
      }
      NDArray* fcInput = resolveSourceArray(slots[i].wiring.inputSourceIndices[0]);
      NDArray* fcWeight = resolveSourceArray(slots[i].wiring.inputSourceIndices[1]);
      NDArray* fcBias = resolveSourceArray(slots[i].wiring.inputSourceIndices[2]);
      if (fcInput == nullptr || fcWeight == nullptr || fcBias == nullptr) {
        DSP_DIAG(COMPILE, "NnapiGraphBackend: null fully-connected input at slot %d", i);
        return false;
      }
      // NNAPI requires input rank >= 2, 2-D weights, and a 1-D bias. Anything
      // else must fall back rather than reach vendor compilation with
      // ambiguous shapes.
      if (fcInput->rankOf() < 2 || fcWeight->rankOf() != 2 ||
          fcBias->rankOf() != 1) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: fully-connected shape contract violated "
                 "at slot %d (input rank %d, weight rank %d, bias rank %d)",
                 i, fcInput->rankOf(), fcWeight->rankOf(), fcBias->rankOf());
        return false;
      }

      const uint32_t weightOperand = inputOperands[1];
      // The weight operand was declared by addOperand, which promotes
      // unsupported floating types to FLOAT32.
      int32_t weightType = toNnapiOperandType(fcWeight->dataType());
      if (weightType < 0) weightType = ANEURALNETWORKS_TENSOR_FLOAT32;

      const uint32_t transposedOperand = nextOperand++;
      ANeuralNetworksOperandType transposedType;
      transposedType.type = weightType;
      transposedType.dimensionCount = 2;
      const uint32_t swappedDims[2] = {
          static_cast<uint32_t>(fcWeight->sizeAt(1)),
          static_cast<uint32_t>(fcWeight->sizeAt(0))};
      transposedType.dimensions = swappedDims;
      transposedType.scale = 0.0f;
      transposedType.zeroPoint = 0;
      const int transposedResult =
          ANeuralNetworksModel_addOperand(model, &transposedType);
      if (transposedResult != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to add transposed weight operand "
                 "at slot %d: %s (%d)",
                 i, nnapiStatusName(transposedResult), transposedResult);
        return false;
      }

      static const LongType fcPerm[2] = {1, 0};
      const uint32_t permOperand =
          addIntVectorOperand(model, fcPerm, 2, nextOperand, vectorStorage);
      const uint32_t transposeInputs[2] = {weightOperand, permOperand};
      const uint32_t transposeOutputs[1] = {transposedOperand};
      const int transposeResult = ANeuralNetworksModel_addOperation(
          model, ANEURALNETWORKS_TRANSPOSE, 2, transposeInputs, 1,
          transposeOutputs);
      if (transposeResult != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to add weight transpose for "
                 "fully-connected op at slot %d: %s (%d)",
                 i, nnapiStatusName(transposeResult), transposeResult);
        return false;
      }
      operationSourceSlots.push_back(i);
      inputOperands[1] = transposedOperand;
    }

    // Add implicit parameters (padding, stride, axis, activation codes, etc.)
    if (!addImplicitParams(model, slots[i], operationOp, inputOperands, nextOperand,
                           externalInputs, numExternalInputs,
                           outputSlots, totalOutputSlots, vectorStorage)) {
      DSP_DIAG(COMPILE, "NnapiGraphBackend: failed to add implicit params for '%s' at slot %d",
                slots[i].ident.opName.c_str(), i);
      return false;
    }

    // Add output operands for this op
    std::vector<uint32_t> outputOperands;
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      int outIdx = slots[i].wiring.outputSlotIndices[o];
      NDArray* arr = nullptr;
      if (outIdx >= 0 && outIdx < totalOutputSlots && outputSlots) {
        arr = outputSlots[outIdx];
      }
      if (!arr) {
        DSP_DIAG(COMPILE, "NnapiGraphBackend: null output array at slot %d output %d (outIdx=%d)",
                  i, o, outIdx);
        return false;
      }

      uint32_t opIdx = 0;
      if (signedPointwise) {
        const auto contractIt =
            signedPointwiseContract.operands.find(outIdx);
        if (contractIt == signedPointwiseContract.operands.end() ||
            !addRawOperandDescriptor(
                ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,
                contractIt->second.nnapiDimensions,
                contractIt->second.scale, contractIt->second.zeroPoint,
                &opIdx)) {
          DSP_DIAG(COMPILE,
                   "NNAPI_SIGNED_POINTWISE_LOWERING_REJECTED seg[%d-%d] "
                   "slot=%d output=%d reason=output_operand_declaration",
                   startSlot, endSlot, i, o);
          return false;
        }
      } else if (!addOperand(model, arr, nextOperand, contiguousCopies,
                             &opIdx)) {
          DSP_DIAG(COMPILE,
                   "NnapiGraphBackend: unsupported output operand type at slot "
                   "%d output %d",
                   i, o);
          return false;
        }
      sourceToOperand[outIdx] = opIdx;
      outputOperands.push_back(opIdx);

      if (externalOutputSet.count(outIdx)) {
        std::vector<LongType> dimensions(static_cast<size_t>(arr->rankOf()));
        for (int dimension = 0; dimension < arr->rankOf(); dimension++) {
          dimensions[static_cast<size_t>(dimension)] = arr->sizeAt(dimension);
        }
        if (signedPointwise) {
          const auto& operandContract =
              signedPointwiseContract.operands.at(outIdx);
          compiled.outputMappings.push_back(
              {outIdx, opIdx, true, arr->dataType(), DataType::INT8,
               std::move(dimensions),
               CompiledModel::BoundaryTransform::DEQUANTIZE_ASYMM_SIGNED,
               operandContract.scale, operandContract.zeroPoint,
               operandContract.admittedAbsoluteMaximum, arr->dataBuffer()});
        } else {
          DataType outputBindingDataType = bindingDataType(arr->dataType());
          compiled.outputMappings.push_back(
              {outIdx, opIdx, true, arr->dataType(), outputBindingDataType,
               std::move(dimensions)});
        }
      }
    }

    if (batchedEmbeddingLookup) {
      const auto& contract = embeddingContractIt->second;
      const DataType intermediateDataType = bindingDataType(gatherOutput->dataType());
      uint32_t flattenedOutputOperand = 0;
      if (intermediateDataType == DataType::UNKNOWN ||
          !addOperandDescriptor(intermediateDataType,
                                contract.flattenedOutputDimensions,
                                &flattenedOutputOperand)) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to declare flattened embedding "
                 "output at slot %d",
                 i);
        return false;
      }
      const uint32_t embeddingOutputs[1] = {flattenedOutputOperand};
      int result = ANeuralNetworksModel_addOperation(
          model, operationOp, static_cast<uint32_t>(inputOperands.size()),
          inputOperands.data(), 1, embeddingOutputs);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to add flattened embedding lookup "
                 "at slot %d: %s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }
      operationSourceSlots.push_back(i);

      const uint32_t outputShapeOperand =
          addShapeOperand(model, gatherOutput, nextOperand, vectorStorage);
      const uint32_t restoreInputs[2] = {flattenedOutputOperand,
                                         outputShapeOperand};
      const uint32_t restoreOutputs[1] = {outputOperands[0]};
      result = ANeuralNetworksModel_addOperation(
          model, ANEURALNETWORKS_RESHAPE, 2, restoreInputs, 1,
          restoreOutputs);
      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to restore batched embedding "
                 "shape at slot %d: %s (%d)",
                 i, nnapiStatusName(result), result);
        return false;
      }
      operationSourceSlots.push_back(i);
    } else {
      const int result = ANeuralNetworksModel_addOperation(
          model, operationOp,
          static_cast<uint32_t>(inputOperands.size()), inputOperands.data(),
          static_cast<uint32_t>(outputOperands.size()), outputOperands.data());

      if (result != ANEURALNETWORKS_NO_ERROR) {
        DSP_DIAG(COMPILE,
                 "NnapiGraphBackend: failed to add op '%s' (NNAPI op code %d) "
                 "at slot %d: %s (%d)",
                 slots[i].ident.opName.c_str(), nnapiOp, i,
                 nnapiStatusName(result), result);
        return false;
      }
      operationSourceSlots.push_back(i);
    }
  }

  // Phase 3: Identify model inputs and outputs
  std::vector<uint32_t> modelInputs;
  for (auto& m : compiled.inputMappings) {
    modelInputs.push_back(m.operand);
  }

  std::vector<uint32_t> modelOutputs;
  for (auto& m : compiled.outputMappings) {
    modelOutputs.push_back(m.operand);
  }

  if (modelOutputs.empty()) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: no external outputs found for segment [%d-%d]",
              startSlot, endSlot);
    return false;
  }

  StableDigest256 modelIoDigest;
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
  compiled.modelIoIdentity = modelIoDigest.hex();
  StableDigest256 completeArtifactDigest;
  completeArtifactDigest.mixString(compiled.backendCacheAbi);
  completeArtifactDigest.mixString(compiled.loweringCacheIdentity);
  completeArtifactDigest.mixString(compiled.modelIoIdentity);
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
    return false;
  }

  // Do not relax FLOAT32 operands to FLOAT16. BF16 source tensors are
  // converted to FLOAT32 at NNAPI boundaries, and transformer reductions and
  // normalization require the declared FLOAT32 range and precision. Relaxing
  // the complete model here changes logits while still reporting a successful
  // accelerator execution.
  result = ANeuralNetworksModel_finish(model);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(COMPILE, "NnapiGraphBackend: model finish failed: %s (%d)",
             nnapiStatusName(result), result);
    return false;
  }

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
  DSP_DIAG(COMPILE, "NNAPI_PHASE compile_admission_begin seg[%d-%d] ops=%d shapeKey=%lld",
            startSlot, endSlot, endSlot - startSlot + 1,
            static_cast<long long>(shapeKey));
  const int segmentOps = endSlot - startSlot + 1;
  if (segmentOps > kMaxNnapiSegmentOps) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: compile admission rejected seg[%d-%d]: %d ops exceeds bounded limit %d; explicit replay",
             startSlot, endSlot, segmentOps, kMaxNnapiSegmentOps);
    return false;
  }
  const std::string currentRequestedOutputIdentity =
      makeRequestedOutputIdentity(requestedOutputSlotIndices,
                                  numRequestedOutputs);
  uint64_t cacheGenerationAtStart = 0;
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    cacheGenerationAtStart = cacheGeneration_;
  }

  bool hasQ4KLowering = false;
  bool hasSignedPointwiseLowering = false;
  std::string currentSourceWeightIdentity;
  std::string currentSourceLoweringIdentity;
  const PublishedBoundaryLookup publishedBoundaryLookup =
      [this](int sourceIndex, NDArray* sourceArray, float& admittedMaximum,
             float& scale, int32_t& zeroPoint) {
        return findPublishedBoundaryCalibration(
            sourceIndex, sourceArray, admittedMaximum, scale, zeroPoint);
      };
  for (int slotIndex = startSlot; slotIndex <= endSlot; ++slotIndex) {
    if (!isQ4KQMatMul(slots[slotIndex])) continue;
    if (segmentOps != 1) {
      DSP_DIAG(COMPILE,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d seg[%d-%d] "
               "reason=non_standalone_compile",
               slotIndex, startSlot, endSlot);
      return false;
    }
    Q4KLoweringContract contract;
    std::string reason;
    if (!resolveQ4KLoweringContract(
            slots[slotIndex], slotIndex, externalInputs, numExternalInputs,
            outputSlots, totalOutputSlots, publishedBoundaryLookup, contract,
            reason)) {
      DSP_DIAG(COMPILE,
               "NNAPI_Q4K_LOWERING_REJECTED slot=%d reason=%s",
               slotIndex, reason.c_str());
      return false;
    }
    hasQ4KLowering = true;
    currentSourceWeightIdentity = contract.packedWeightDigest;
    currentSourceLoweringIdentity = contract.sourceLoweringIdentity;
  }
  if (selectedDeviceName_ == requiredDeviceName_ &&
      selectedDeviceType_ == ANEURALNETWORKS_DEVICE_ACCELERATOR &&
      selectedDeviceFeatureLevel_ >= ANEURALNETWORKS_FEATURE_LEVEL_4 &&
      isSignedPointwiseSegment(slots, startSlot, endSlot)) {
    SignedPointwiseLoweringContract contract;
    std::string reason;
    if (!resolveSignedPointwiseLoweringContract(
            slots, startSlot, endSlot, externalInputs, numExternalInputs,
            outputSlots, totalOutputSlots, publishedBoundaryLookup, contract,
            reason)) {
      DSP_DIAG(COMPILE,
               "NNAPI_SIGNED_POINTWISE_LOWERING_REJECTED seg[%d-%d] reason=%s",
               startSlot, endSlot, reason.c_str());
      return false;
    }
    hasSignedPointwiseLowering = true;
    currentSourceLoweringIdentity = contract.loweringIdentity;
  }
  const bool hasCalibratedLowering =
      hasQ4KLowering || hasSignedPointwiseLowering;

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
        existing->requestedOutputIdentity ==
            currentRequestedOutputIdentity &&
        (!hasCalibratedLowering ||
         (existing->sourceLoweringIdentity == currentSourceLoweringIdentity &&
          (!hasQ4KLowering ||
           existing->sourceWeightIdentity == currentSourceWeightIdentity)))) {
      lastCompilationAudit_ = existing->compilationAudit;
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
    return false;
  }

  auto compiled = std::make_shared<CompiledModel>();
  compiled->startSlot = startSlot;
  compiled->endSlot = endSlot;
  compiled->shapeKey = shapeKey;
  compiled->requestedOutputIdentity = currentRequestedOutputIdentity;

  // Build the model graph
  DSP_DIAG(COMPILE, "NNAPI_PHASE model_build_begin seg[%d-%d]", startSlot, endSlot);
  std::vector<int> operationSourceSlots;
  if (!buildModel(model, *compiled, slots, startSlot, endSlot,
                  externalInputs, numExternalInputs,
                  outputSlots, totalOutputSlots, totalSlots,
                  requestedOutputSlotIndices, numRequestedOutputs,
                  operationSourceSlots)) {
    ANeuralNetworksModel_free(model);
    return false;
  }

  compiled->model = model;
  DSP_DIAG(COMPILE, "NNAPI_PHASE model_build_done seg[%d-%d] inputs=%d outputs=%d",
            startSlot, endSlot,
            static_cast<int>(compiled->inputMappings.size()),
            static_cast<int>(compiled->outputMappings.size()));

  // Compile the model. Accelerator-only builds must classify the finished
  // model against the required device and pin compilation to that exact device.
  // ANeuralNetworksCompilation_create() is intentionally forbidden here because
  // Android may otherwise partition or fall back to a CPU NNAPI implementation.
  DSP_DIAG(COMPILE, "NNAPI_PHASE compilation_create_begin seg[%d-%d]", startSlot, endSlot);
  ANeuralNetworksCompilation* compilation = nullptr;
#if defined(SD_NNAPI_ACCELERATOR_ONLY)
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 29
  if (requiredDevice_ == nullptr) {
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_COMPILE_REJECTED seg[%d-%d] required=%s reason=device_not_selected",
             startSlot, endSlot, requiredDeviceName_.c_str());
    return false;
  }

  const ANeuralNetworksDevice* devices[] = {requiredDevice_};
  const int operationCount = static_cast<int>(operationSourceSlots.size());
  if (operationCount <= 0) {
    DSP_DIAG(COMPILE,
             "NNAPI_DEVICE_CLASSIFICATION_FAILED seg[%d-%d] reason=no_emitted_operations",
             startSlot, endSlot);
    return false;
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
    return false;
  }

  int supportedCount = 0;
  for (int operationIndex = 0; operationIndex < operationCount; ++operationIndex) {
    if (supportedOperations[operationIndex]) {
      ++supportedCount;
      continue;
    }
    const int slotIndex = operationSourceSlots[static_cast<size_t>(operationIndex)];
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
    return false;
  }

  result = ANeuralNetworksCompilation_createForDevices(model, devices, 1, &compilation);
#else
  DSP_DIAG(COMPILE,
           "NNAPI_DEVICE_COMPILE_REJECTED seg[%d-%d] required=%s reason=api_below_29",
           startSlot, endSlot, requiredDeviceName_.c_str());
  return false;
#endif
#else
  result = ANeuralNetworksCompilation_create(model, &compilation);
#endif
  if (result != ANEURALNETWORKS_NO_ERROR || !compilation) {
    DSP_DIAG(COMPILE,
             "NnapiGraphBackend: failed to create compilation for device '%s': %s (%d)",
             selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
             nnapiStatusName(result), result);
    return false;
  }
  compiled->compilation = compilation;

  ANeuralNetworksCompilation_setPreference(compilation, preference_);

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
    StableDigest256 deviceIdentity;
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
    return false;
  }

  compiled->valid = true;
  DSP_DIAG(COMPILE,
           "NNAPI_DEVICE_COMPILATION_COMMITTED device=%s type=%d feature_level=%lld seg[%d-%d]",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           selectedDeviceType_, static_cast<long long>(selectedDeviceFeatureLevel_),
           startSlot, endSlot);
  DSP_DIAG(COMPILE, "NNAPI_PHASE compilation_finish_done seg[%d-%d]", startSlot, endSlot);

  // Build compilation audit from the actual emitted operation-to-slot map.
  // Reaching this point means every emitted operation was classified against
  // the pinned device and the complete model compiled successfully.
  const std::unordered_set<int> compiledSourceSlots(
      operationSourceSlots.begin(), operationSourceSlots.end());
  for (int i = startSlot; i <= endSlot; i++) {
    CompilationAuditEntry entry;
    entry.slotIndex = i;
    entry.opName = slots[i].ident.opName;
    int minApi = getMinApiLevel(slots[i].ident.opName);
    entry.wasCompiled = compiledSourceSlots.count(i) != 0;
    if (!entry.wasCompiled) {
      if (apiLevel_ < minApi) {
        entry.reason = "requires API " + std::to_string(minApi) + " (device is " +
                       std::to_string(apiLevel_) + ")";
      } else {
        entry.reason = "no NNAPI op mapping";
      }
    }
    compiled->compilationAudit.push_back(entry);
  }
  const bool completeAudit = std::all_of(
      compiled->compilationAudit.begin(), compiled->compilationAudit.end(),
      [](const CompilationAuditEntry& entry) { return entry.wasCompiled; });
  if (!completeAudit) {
    DSP_DIAG(COMPILE,
             "NNAPI_COMPILATION_AUDIT_REJECTED device=%s seg[%d-%d] "
             "reason=uncovered_source_slot",
             selectedDeviceName_.empty() ? "nnapi-default"
                                         : selectedDeviceName_.c_str(),
             startSlot, endSlot);
    return false;
  }

  DSP_DIAG(COMPILE, "NnapiGraphBackend: compiled segment [%d-%d] with %d inputs, %d outputs (%d ops) on API %d",
            startSlot, endSlot,
            static_cast<int>(compiled->inputMappings.size()),
            static_cast<int>(compiled->outputMappings.size()),
            endSlot - startSlot + 1,
            apiLevel_);

  // The segment is the sole strong owner. The singleton keeps weak references
  // only so an explicit global invalidation can still release driver resources.
  {
    std::lock_guard<std::mutex> lock(cacheMtx_);
    if (cacheGeneration_ != cacheGenerationAtStart) {
      DSP_DIAG(COMPILE,
               "NNAPI_ARTIFACT_PUBLICATION_CANCELLED seg[%d-%d] "
               "compile_generation=%llu current_generation=%llu",
               startSlot, endSlot,
               static_cast<unsigned long long>(cacheGenerationAtStart),
               static_cast<unsigned long long>(cacheGeneration_));
      return false;
    }
    compiledArtifacts_.erase(
        std::remove_if(
            compiledArtifacts_.begin(), compiledArtifacts_.end(),
            [](const std::weak_ptr<CompiledModel>& artifact) {
              return artifact.expired();
            }),
        compiledArtifacts_.end());
    compiledArtifacts_.push_back(compiled);
    lastCompilationAudit_ = compiled->compilationAudit;
    seg.compilationAudit = compiled->compilationAudit;
    seg.setCompiledGraphBackendArtifact(
        this, shapeKey, compiled, compiled->ownedBytes());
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

  auto matchesCompiledDescriptor = [](NDArray* array, DataType expectedDataType,
                                      const std::vector<LongType>& expectedDimensions) {
    if (!array || array->dataType() != expectedDataType ||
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

  // Create execution
  ANeuralNetworksExecution* execution = nullptr;
  int result = ANeuralNetworksExecution_create(compiled->compilation, &execution);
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
  // Feature level 5 lets the compilation describe the alignment and trailing
  // padding its selected driver expects. Opt in before binding any operands so
  // output lengths may include that padding. Tensor accelerators can otherwise
  // access a full transfer unit past the raw tensor payload.
  const bool usePreferredBufferLayout = apiLevel_ >= 31;
  if (usePreferredBufferLayout) {
    result = ANeuralNetworksExecution_enableInputAndOutputPadding(execution, true);
    if (result != ANEURALNETWORKS_NO_ERROR) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: failed to enable NNAPI operand padding: %s (%d)",
               nnapiStatusName(result), result);
      ANeuralNetworksExecution_free(execution);
      return nnapiApiFailure(
          startSlot, endSlot, executionDevice,
          "ANeuralNetworksExecution_enableInputAndOutputPadding", result);
    }
  }
#else
  const bool usePreferredBufferLayout = false;
#endif

  // Temporary contiguous copies for non-contiguous input arrays
  std::vector<std::unique_ptr<NDArray>> contiguousInputCopies;
  std::vector<std::vector<int8_t>> quantizedInputCopies;
  quantizedInputCopies.reserve(compiled->inputMappings.size());

  // Padded input staging buffers (API 31+). With input/output padding enabled
  // the driver may access input buffers in padded chunks; bind aligned,
  // padded staging instead of exact-size buffers so the driver never reads
  // past the logical tensor payload. Entries must outlive the execution.
  struct StagedInputBuffer {
    std::vector<uint8_t> storage;
    size_t dataOffset = 0;
    size_t boundBytes = 0;

    uint8_t* data() { return storage.data() + dataOffset; }
  };
  std::vector<StagedInputBuffer> stagedInputs;
  stagedInputs.reserve(compiled->inputMappings.size());

  // Set inputs — map source indices to actual NDArray buffers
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
      ANeuralNetworksExecution_free(execution);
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
      ANeuralNetworksExecution_free(execution);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI input target has no valid DataBuffer: input=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }

    if (!matchesCompiledDescriptor(arr, mapping.sourceDataType,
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
      ANeuralNetworksExecution_free(execution);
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

    void* buffer = nullptr;
    size_t bufferSize = 0;
    if (mapping.boundaryTransform ==
        CompiledModel::BoundaryTransform::QUANTIZE_ASYMM_SIGNED) {
      const bool signedPointwise =
          compiled->backendCacheAbi == kTensorG3SignedPointwiseLoweringAbi;
      if (!std::isfinite(mapping.quantizationScale) ||
          mapping.quantizationScale <= 0.0f ||
          (!signedPointwise && mapping.quantizationZeroPoint != 0) ||
          (mapping.sourceDataType != DataType::FLOAT32 &&
           mapping.sourceDataType != DataType::HALF)) {
        if (signedPointwise) {
          DSP_DIAG(EXECUTE,
                   "NNAPI_SIGNED_POINTWISE_INPUT_QUANTIZATION_FAILED "
                   "seg[%d-%d] input=%u source_slot=%d dtype=%d scale=%.8g",
                   startSlot, endSlot, idx, mapping.sourceIndex,
                   static_cast<int>(mapping.sourceDataType),
                   mapping.quantizationScale);
        } else {
          DSP_DIAG(EXECUTE,
                   "NNAPI_Q4K_INPUT_QUANTIZATION_FAILED seg[%d-%d] input=%u "
                   "source_slot=%d dtype=%d scale=%.8g",
                   startSlot, endSlot, idx, mapping.sourceIndex,
                   static_cast<int>(mapping.sourceDataType),
                   mapping.quantizationScale);
        }
        ANeuralNetworksExecution_free(execution);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            std::string(signedPointwise
                            ? "NNAPI signed-pointwise input quantization metadata is invalid"
                            : "NNAPI Q4K input quantization metadata is invalid") +
                ": input=" + std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", dtype=" +
                std::to_string(static_cast<int>(mapping.sourceDataType)) +
                ", scale=" + std::to_string(mapping.quantizationScale) +
                ", zeroPoint=" + std::to_string(mapping.quantizationZeroPoint));
      }
      quantizedInputCopies.emplace_back(
          static_cast<size_t>(contiguous->lengthOf()));
      auto& quantized = quantizedInputCopies.back();
      LongType saturatedLow = 0;
      LongType saturatedHigh = 0;
      float observedMinimum = std::numeric_limits<float>::infinity();
      float observedMaximum = -std::numeric_limits<float>::infinity();
      float observedAbsoluteMaximum = 0.0f;
      const float* floatValues =
          mapping.sourceDataType == DataType::FLOAT32
              ? contiguous->bufferAsT<float>()
              : nullptr;
      const float16* halfValues =
          mapping.sourceDataType == DataType::HALF
              ? contiguous->bufferAsT<float16>()
              : nullptr;
      const bool affineSigned = mapping.quantizationZeroPoint != 0;
      const float admittedAbsoluteMaximum =
          mapping.calibrationAbsoluteMaximum >= 0.0f
              ? std::nextafter(mapping.calibrationAbsoluteMaximum,
                               std::numeric_limits<float>::infinity())
              : mapping.quantizationScale *
                    sd::ops::helpers::SYMMETRIC_INT8_QUANT_MAX;
      const float admittedMinimum = affineSigned
          ? (static_cast<int32_t>(std::numeric_limits<int8_t>::min()) -
             mapping.quantizationZeroPoint) * mapping.quantizationScale
          : -admittedAbsoluteMaximum;
      const float admittedMaximum = affineSigned
          ? (static_cast<int32_t>(std::numeric_limits<int8_t>::max()) -
             mapping.quantizationZeroPoint) * mapping.quantizationScale
          : admittedAbsoluteMaximum;
      for (LongType element = 0; element < contiguous->lengthOf(); ++element) {
        const float value = floatValues != nullptr
                                ? floatValues[element]
                                : static_cast<float>(halfValues[element]);
        if (!std::isfinite(value)) {
          if (signedPointwise) {
            DSP_DIAG(EXECUTE,
                     "NNAPI_SIGNED_POINTWISE_INPUT_QUANTIZATION_FAILED "
                     "seg[%d-%d] input=%u source_slot=%d element=%lld "
                     "reason=non_finite",
                     startSlot, endSlot, idx, mapping.sourceIndex,
                     static_cast<long long>(element));
          } else {
            DSP_DIAG(EXECUTE,
                     "NNAPI_Q4K_INPUT_QUANTIZATION_FAILED seg[%d-%d] input=%u "
                     "source_slot=%d element=%lld reason=non_finite",
                     startSlot, endSlot, idx, mapping.sourceIndex,
                     static_cast<long long>(element));
          }
          ANeuralNetworksExecution_free(execution);
          return nnapiFailure(
              startSlot, endSlot, executionDevice,
              std::string(signedPointwise
                              ? "NNAPI signed-pointwise input contains a non-finite value"
                              : "NNAPI Q4K input contains a non-finite value") +
                  ": input=" + std::to_string(idx) + ", sourceSlot=" +
                  std::to_string(mapping.sourceIndex) + ", element=" +
                  std::to_string(element));
        }
        observedMinimum = std::min(observedMinimum, value);
        observedMaximum = std::max(observedMaximum, value);
        observedAbsoluteMaximum =
            std::max(observedAbsoluteMaximum, std::abs(value));
        if (value < std::nextafter(
                        admittedMinimum,
                        -std::numeric_limits<float>::infinity())) {
          ++saturatedLow;
        } else if (value > std::nextafter(
                               admittedMaximum,
                               std::numeric_limits<float>::infinity())) {
          ++saturatedHigh;
        }
        if (affineSigned) {
          const float shifted =
              std::round(value / mapping.quantizationScale) +
              static_cast<float>(mapping.quantizationZeroPoint);
          const float clamped = std::max(
              static_cast<float>(std::numeric_limits<int8_t>::min()),
              std::min(
                  static_cast<float>(std::numeric_limits<int8_t>::max()),
                  shifted));
          quantized[static_cast<size_t>(element)] =
              static_cast<int8_t>(clamped);
        } else {
          quantized[static_cast<size_t>(element)] =
              sd::ops::helpers::quantizeSymmetricInt8(
                  value, mapping.quantizationScale);
        }
      }
      if (saturatedLow != 0 || saturatedHigh != 0) {
        if (signedPointwise) {
          DSP_DIAG(
              FALLBACK,
              "NNAPI_SIGNED_POINTWISE_PLAN_RANGE_REJECTED seg[%d-%d] input=%u "
              "source_slot=%d admitted_absmax=%.8g scale=%.8g "
              "observed_min=%.8g observed_max=%.8g observed_absmax=%.8g "
              "saturated_low=%lld saturated_high=%lld "
              "reason=outside_plan_calibration",
              startSlot, endSlot, idx, mapping.sourceIndex,
              mapping.calibrationAbsoluteMaximum, mapping.quantizationScale,
              observedMinimum, observedMaximum, observedAbsoluteMaximum,
              static_cast<long long>(saturatedLow),
              static_cast<long long>(saturatedHigh));
        } else {
          DSP_DIAG(
              FALLBACK,
              "NNAPI_Q4K_PLAN_RANGE_REJECTED seg[%d-%d] input=%u "
              "source_slot=%d admitted_absmax=%.8g scale=%.8g "
              "observed_min=%.8g observed_max=%.8g observed_absmax=%.8g "
              "saturated_low=%lld saturated_high=%lld "
              "reason=outside_plan_calibration",
              startSlot, endSlot, idx, mapping.sourceIndex,
              mapping.calibrationAbsoluteMaximum, mapping.quantizationScale,
              observedMinimum, observedMaximum, observedAbsoluteMaximum,
              static_cast<long long>(saturatedLow),
              static_cast<long long>(saturatedHigh));
        }
        ANeuralNetworksExecution_free(execution);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            std::string(signedPointwise
                            ? "NNAPI signed-pointwise input exceeded the compiled calibration range"
                            : "NNAPI Q4K input exceeded the compiled calibration range") +
                ": input=" + std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", observedMin=" +
                std::to_string(observedMinimum) + ", observedMax=" +
                std::to_string(observedMaximum) + ", admittedMin=" +
                std::to_string(admittedMinimum) + ", admittedMax=" +
                std::to_string(admittedMaximum) + ", saturatedLow=" +
                std::to_string(saturatedLow) + ", saturatedHigh=" +
                std::to_string(saturatedHigh));
      }
      buffer = quantized.data();
      bufferSize = quantized.size() * sizeof(int8_t);
      if (signedPointwise) {
        DSP_DIAG(EXECUTE,
                 "NNAPI_SIGNED_POINTWISE_INPUT_QUANTIZED seg[%d-%d] input=%u "
                 "source_slot=%d elements=%lld admitted_absmax=%.8g "
                 "scale=%.8g zero_point=%d",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 static_cast<long long>(contiguous->lengthOf()),
                 mapping.calibrationAbsoluteMaximum,
                 mapping.quantizationScale, mapping.quantizationZeroPoint);
      } else {
        DSP_DIAG(EXECUTE,
                 "NNAPI_Q4K_INPUT_QUANTIZED seg[%d-%d] input=%u "
                 "source_slot=%d elements=%lld scale=%.8g zero_point=%d "
                 "saturated_low=%lld saturated_high=%lld",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 static_cast<long long>(contiguous->lengthOf()),
                 mapping.quantizationScale, mapping.quantizationZeroPoint,
                 static_cast<long long>(saturatedLow),
                 static_cast<long long>(saturatedHigh));
      }
    } else {
      if (mapping.sourceDataType == DataType::INT64 &&
          mapping.bindingDataType == DataType::INT32) {
        const LongType* values = contiguous->bufferAsT<LongType>();
        for (LongType element = 0; element < contiguous->lengthOf(); ++element) {
          if (values[element] < std::numeric_limits<int32_t>::min() ||
              values[element] > std::numeric_limits<int32_t>::max()) {
            DSP_DIAG(EXECUTE,
                     "NNAPI_GATHER_INDEX_RANGE seg[%d-%d] input=%u "
                     "source_slot=%d element=%lld value=%lld",
                     startSlot, endSlot, idx, mapping.sourceIndex,
                     static_cast<long long>(element),
                     static_cast<long long>(values[element]));
            ANeuralNetworksExecution_free(execution);
            return nnapiFailure(
                startSlot, endSlot, executionDevice,
                "NNAPI gather index cannot be represented as INT32: input=" +
                    std::to_string(idx) + ", sourceSlot=" +
                    std::to_string(mapping.sourceIndex) + ", element=" +
                    std::to_string(element) + ", value=" +
                    std::to_string(values[element]));
          }
        }
      }

      // Bind the representation that addOperand() compiled into the model.
      if (contiguous->dataType() != mapping.bindingDataType) {
        auto cast =
            std::make_unique<NDArray>(contiguous->cast(mapping.bindingDataType));
        contiguous = cast.get();
        contiguousInputCopies.push_back(std::move(cast));
      }
      if (!matchesCompiledDescriptor(contiguous, mapping.bindingDataType,
                                     mapping.dimensions)) {
        DSP_DIAG(EXECUTE,
                 "NNAPI_OPERAND_DESCRIPTOR_MISMATCH kind=bound_input "
                 "seg[%d-%d] input=%u source_slot=%d expected_dtype=%d "
                 "actual_dtype=%d",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 static_cast<int>(mapping.bindingDataType),
                 static_cast<int>(contiguous->dataType()));
        ANeuralNetworksExecution_free(execution);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            "NNAPI cast input still differs from the compiled operand: input=" +
                std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", expectedDtype=" +
                std::to_string(static_cast<int>(mapping.bindingDataType)) +
                ", actualDtype=" +
                std::to_string(static_cast<int>(contiguous->dataType())));
      }
      buffer = contiguous->buffer();
      bufferSize = contiguous->lengthOf() * contiguous->sizeOfT();
    }

#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usePreferredBufferLayout) {
      uint32_t preferredAlignment = 1;
      uint32_t preferredPadding = 1;
      int layoutStatus =
          ANeuralNetworksCompilation_getPreferredMemoryAlignmentForInput(
              compiled->compilation, idx, &preferredAlignment);
      if (layoutStatus == ANEURALNETWORKS_NO_ERROR) {
        layoutStatus =
            ANeuralNetworksCompilation_getPreferredMemoryPaddingForInput(
                compiled->compilation, idx, &preferredPadding);
      }
      if (layoutStatus == ANEURALNETWORKS_NO_ERROR &&
          preferredAlignment != 0 &&
          (preferredAlignment & (preferredAlignment - 1)) == 0 &&
          preferredPadding != 0 &&
          (preferredPadding & (preferredPadding - 1)) == 0 &&
          (preferredAlignment > 1 || preferredPadding > 1)) {
        const size_t paddingMask = static_cast<size_t>(preferredPadding - 1);
        const size_t alignmentSlack = static_cast<size_t>(preferredAlignment - 1);
        if (bufferSize >
            std::numeric_limits<size_t>::max() - paddingMask - alignmentSlack) {
          ANeuralNetworksExecution_free(execution);
          return nnapiFailure(
              startSlot, endSlot, executionDevice,
              "NNAPI input staging size overflow: input=" +
                  std::to_string(idx) + ", rawBytes=" +
                  std::to_string(bufferSize) + ", alignment=" +
                  std::to_string(preferredAlignment) + ", padding=" +
                  std::to_string(preferredPadding));
        }
        const size_t boundBytes = (bufferSize + paddingMask) & ~paddingMask;

        stagedInputs.emplace_back();
        auto& staging = stagedInputs.back();
        staging.storage.assign(alignmentSlack + boundBytes,
                               static_cast<uint8_t>(0));
        const uintptr_t storageAddress =
            reinterpret_cast<uintptr_t>(staging.storage.data());
        const uintptr_t alignedDataAddress =
            (storageAddress + alignmentSlack) &
            ~static_cast<uintptr_t>(alignmentSlack);
        staging.dataOffset =
            static_cast<size_t>(alignedDataAddress - storageAddress);
        staging.boundBytes = boundBytes;
        std::memcpy(staging.data(), buffer, bufferSize);
        std::fill(staging.data() + bufferSize,
                  staging.data() + boundBytes, static_cast<uint8_t>(0));

        DSP_DIAG(EXECUTE,
                 "NNAPI_INPUT_STAGING seg[%d-%d] input=%u source_slot=%d "
                 "raw_bytes=%zu bound_bytes=%zu alignment=%u padding=%u",
                 startSlot, endSlot, idx, mapping.sourceIndex, bufferSize,
                 boundBytes, preferredAlignment, preferredPadding);
        buffer = staging.data();
        bufferSize = boundBytes;
      }
    }
#endif

    result = ANeuralNetworksExecution_setInput(
        execution, idx, nullptr, buffer, bufferSize);
    if (result != ANEURALNETWORKS_NO_ERROR) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: setInput failed for idx %d: %s (%d)",
               idx, nnapiStatusName(result), result);
      ANeuralNetworksExecution_free(execution);
      return nnapiApiFailure(startSlot, endSlot, executionDevice,
                             "ANeuralNetworksExecution_setInput", result);
    }
  }

  // Bind every output to host-owned storage using the alignment and trailing
  // padding requested by the selected compilation. Keep guards outside the
  // driver-visible region and construct NDArray metadata only after execution.
  struct StagedOutputBuffer {
    std::vector<uint8_t> storage;
    size_t dataOffset = 0;
    size_t rawBytes = 0;
    size_t boundBytes = 0;
    uint32_t alignment = 1;
    uint32_t padding = 1;

    uint8_t* data() { return storage.data() + dataOffset; }
  };
  std::vector<StagedOutputBuffer> stagedOutputs;
  stagedOutputs.reserve(compiled->outputMappings.size());

  for (uint32_t idx = 0; idx < compiled->outputMappings.size(); idx++) {
    auto& mapping = compiled->outputMappings[idx];
    NDArray* arr = nullptr;

    if (mapping.sourceIndex >= 0 && mapping.sourceIndex < totalOutputSlots && outputSlots) {
      arr = outputSlots[mapping.sourceIndex];
    }

    if (!arr) {
      DSP_DIAG(EXECUTE, "NnapiGraphBackend: null output array for source %d", mapping.sourceIndex);
      ANeuralNetworksExecution_free(execution);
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
      ANeuralNetworksExecution_free(execution);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output target has no valid DataBuffer before binding: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex));
    }
    recordOutputTargetIdentity("before_bind", idx, mapping.sourceIndex, arr);
    if (!matchesCompiledDescriptor(arr, mapping.sourceDataType,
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
      ANeuralNetworksExecution_free(execution);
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

    uint32_t preferredAlignment = 1;
    uint32_t preferredPadding = 1;
#if defined(__ANDROID_API__) && __ANDROID_API__ >= 31
    if (usePreferredBufferLayout) {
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
        ANeuralNetworksExecution_free(execution);
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            "NNAPI preferred output layout is invalid: output=" +
                std::to_string(idx) + ", apiStatus=" +
                nnapiStatusName(result) + " (" + std::to_string(result) +
                "), alignment=" + std::to_string(preferredAlignment) +
                ", padding=" + std::to_string(preferredPadding));
      }
    }
#endif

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
      ANeuralNetworksExecution_free(execution);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output staging capacity is invalid: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", length=" +
              std::to_string(outputLength) + ", elementBytes=" +
              std::to_string(elementSize));
    }

    const size_t rawBytes = static_cast<size_t>(outputLength) * elementSize;
    const size_t paddingMask = static_cast<size_t>(preferredPadding - 1);
    const size_t alignmentSlack = static_cast<size_t>(preferredAlignment - 1);
    if (rawBytes > maxBufferBytes - paddingMask) {
      ANeuralNetworksExecution_free(execution);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output padded-size overflow: output=" +
              std::to_string(idx) + ", rawBytes=" +
              std::to_string(rawBytes) + ", padding=" +
              std::to_string(preferredPadding));
    }
    const size_t boundBytes = (rawBytes + paddingMask) & ~paddingMask;
    const size_t guardBytes = 2 * kNnapiOutputGuardBytes;
    if (alignmentSlack > maxBufferBytes - guardBytes ||
        boundBytes > maxBufferBytes - guardBytes - alignmentSlack) {
      ANeuralNetworksExecution_free(execution);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI output guarded staging-size overflow: output=" +
              std::to_string(idx) + ", boundBytes=" +
              std::to_string(boundBytes) + ", alignment=" +
              std::to_string(preferredAlignment) + ", guardBytes=" +
              std::to_string(guardBytes));
    }

    stagedOutputs.emplace_back();
    auto& staging = stagedOutputs.back();
    staging.storage.assign(guardBytes + alignmentSlack + boundBytes,
                           kNnapiOutputGuardValue);
    const uintptr_t storageAddress =
        reinterpret_cast<uintptr_t>(staging.storage.data());
    const uintptr_t minimumDataAddress =
        storageAddress + kNnapiOutputGuardBytes;
    const uintptr_t alignedDataAddress =
        (minimumDataAddress + alignmentSlack) & ~static_cast<uintptr_t>(alignmentSlack);
    staging.dataOffset = static_cast<size_t>(alignedDataAddress - storageAddress);
    staging.rawBytes = rawBytes;
    staging.boundBytes = boundBytes;
    staging.alignment = preferredAlignment;
    staging.padding = preferredPadding;
    std::fill(staging.data(), staging.data() + boundBytes,
              static_cast<uint8_t>(0));

    void* buffer = staging.data();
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

    result = ANeuralNetworksExecution_setOutput(
        execution, idx, nullptr, buffer, boundBytes);
    if (result != ANEURALNETWORKS_NO_ERROR) {
      DSP_DIAG(EXECUTE,
               "NnapiGraphBackend: setOutput failed for idx %d: %s (%d)",
               idx, nnapiStatusName(result), result);
      ANeuralNetworksExecution_free(execution);
      return nnapiApiFailure(startSlot, endSlot, executionDevice,
                             "ANeuralNetworksExecution_setOutput", result);
    }
  }

  // Execute synchronously via startCompute + wait. In accelerator-only builds
  // this compilation was created exclusively for selectedDeviceName_.
  DSP_DIAG(EXECUTE,
           "NNAPI_DEVICE_EXECUTE_BEGIN device=%s seg[%d-%d]",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           startSlot, endSlot);
  DSP_DIAG(EXECUTE, "NNAPI_PHASE start_compute_begin seg[%d-%d]", startSlot, endSlot);
  ANeuralNetworksEvent* event = nullptr;
  result = ANeuralNetworksExecution_startCompute(execution, &event);
  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(EXECUTE, "NnapiGraphBackend: startCompute failed: %s (%d)",
             nnapiStatusName(result), result);
    ANeuralNetworksExecution_free(execution);
    return nnapiApiFailure(startSlot, endSlot, executionDevice,
                           "ANeuralNetworksExecution_startCompute", result);
  }

  DSP_DIAG(EXECUTE, "NNAPI_PHASE event_wait_begin seg[%d-%d]", startSlot, endSlot);
  result = ANeuralNetworksEvent_wait(event);
  DSP_DIAG(EXECUTE,
           "NNAPI_PHASE event_wait_done seg[%d-%d] status=%s (%d)",
           startSlot, endSlot, nnapiStatusName(result), result);
  ANeuralNetworksEvent_free(event);
  ANeuralNetworksExecution_free(execution);

  if (result != ANEURALNETWORKS_NO_ERROR) {
    DSP_DIAG(EXECUTE,
             "NnapiGraphBackend: execution failed for segment [%d-%d]: %s (%d)",
             startSlot, endSlot, nnapiStatusName(result), result);
    return nnapiApiFailure(startSlot, endSlot, executionDevice,
                           "ANeuralNetworksEvent_wait", result);
  }

  // Publish accelerator outputs only after the event completed. Staging data
  // is copied or converted into the DynamicShapePlan-owned target here.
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

    auto& staging = stagedOutputs[idx];
    const bool prefixGuardIntact = std::all_of(
        staging.storage.begin(), staging.storage.begin() + staging.dataOffset,
        [](uint8_t value) { return value == kNnapiOutputGuardValue; });
    const bool suffixGuardIntact = std::all_of(
        staging.storage.begin() + staging.dataOffset + staging.boundBytes,
        staging.storage.end(),
        [](uint8_t value) { return value == kNnapiOutputGuardValue; });
    if (!prefixGuardIntact || !suffixGuardIntact) {
      DSP_DIAG(EXECUTE,
               "NNAPI_OUTPUT_GUARD_CORRUPTION seg[%d-%d] output=%u "
               "source_slot=%d raw_bytes=%zu bound_bytes=%zu alignment=%u "
               "padding=%u prefix_intact=%d suffix_intact=%d",
               startSlot, endSlot, idx, mapping.sourceIndex,
               staging.rawBytes, staging.boundBytes, staging.alignment,
               staging.padding, prefixGuardIntact ? 1 : 0,
               suffixGuardIntact ? 1 : 0);
      return nnapiFailure(
          startSlot, endSlot, executionDevice,
          "NNAPI driver wrote outside the bound output buffer: output=" +
              std::to_string(idx) + ", sourceSlot=" +
              std::to_string(mapping.sourceIndex) + ", rawBytes=" +
              std::to_string(staging.rawBytes) + ", boundBytes=" +
              std::to_string(staging.boundBytes) + ", prefixGuardIntact=" +
              std::to_string(prefixGuardIntact ? 1 : 0) +
              ", suffixGuardIntact=" +
              std::to_string(suffixGuardIntact ? 1 : 0));
    }

    std::vector<LongType> stagingShape = mapping.dimensions;
    if (mapping.boundaryTransform ==
        CompiledModel::BoundaryTransform::DEQUANTIZE_ASYMM_SIGNED) {
      const bool signedPointwise =
          compiled->backendCacheAbi == kTensorG3SignedPointwiseLoweringAbi;
      const bool q4KBoundary =
          compiled->backendCacheAbi == kTensorG3Q4LoweringAbi;
      if (mapping.bindingDataType != DataType::INT8 ||
          !std::isfinite(mapping.quantizationScale) ||
          mapping.quantizationScale <= 0.0f) {
        if (signedPointwise) {
          DSP_DIAG(EXECUTE,
                   "NNAPI_SIGNED_POINTWISE_OUTPUT_DEQUANTIZATION_FAILED "
                   "seg[%d-%d] output=%u source_slot=%d binding_dtype=%d "
                   "scale=%.8g",
                   startSlot, endSlot, idx, mapping.sourceIndex,
                   static_cast<int>(mapping.bindingDataType),
                   mapping.quantizationScale);
        } else {
          DSP_DIAG(EXECUTE,
                   "NNAPI_Q4K_OUTPUT_DEQUANTIZATION_FAILED seg[%d-%d] output=%u "
                   "source_slot=%d binding_dtype=%d scale=%.8g",
                   startSlot, endSlot, idx, mapping.sourceIndex,
                   static_cast<int>(mapping.bindingDataType),
                   mapping.quantizationScale);
        }
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            std::string(signedPointwise
                            ? "NNAPI signed-pointwise output dequantization metadata is invalid"
                            : "NNAPI Q4K output dequantization metadata is invalid") +
                ": output=" + std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", bindingDtype=" +
                std::to_string(static_cast<int>(mapping.bindingDataType)) +
                ", scale=" + std::to_string(mapping.quantizationScale));
      }
      std::vector<float> dequantizedValues(
          static_cast<size_t>(arr->lengthOf()));
      const auto* quantizedValues =
          reinterpret_cast<const int8_t*>(staging.data());
      float minimumValue = std::numeric_limits<float>::infinity();
      float maximumValue = -std::numeric_limits<float>::infinity();
      LongType endpointLow = 0;
      LongType endpointHigh = 0;
      for (LongType element = 0; element < arr->lengthOf(); ++element) {
        if (quantizedValues[element] < -126) {
          ++endpointLow;
        } else if (quantizedValues[element] > 126) {
          ++endpointHigh;
        }
        const float value =
            (static_cast<int32_t>(quantizedValues[element]) -
             mapping.quantizationZeroPoint) *
            mapping.quantizationScale;
        dequantizedValues[static_cast<size_t>(element)] = value;
        minimumValue = std::min(minimumValue, value);
        maximumValue = std::max(maximumValue, value);
      }
      if (q4KBoundary && (endpointLow != 0 || endpointHigh != 0)) {
        DSP_DIAG(
            FALLBACK,
            "NNAPI_Q4K_OUTPUT_RANGE_REJECTED seg[%d-%d] output=%u "
            "source_slot=%d admitted_absmax=%.8g scale=%.8g "
            "endpoint_low=%lld endpoint_high=%lld "
            "reason=quantized_endpoint_saturation",
            startSlot, endSlot, idx, mapping.sourceIndex,
            mapping.calibrationAbsoluteMaximum, mapping.quantizationScale,
            static_cast<long long>(endpointLow),
            static_cast<long long>(endpointHigh));
        return nnapiFailure(
            startSlot, endSlot, executionDevice,
            "NNAPI Q4K output reached reserved saturation endpoints: output=" +
                std::to_string(idx) + ", sourceSlot=" +
                std::to_string(mapping.sourceIndex) + ", endpointLow=" +
                std::to_string(endpointLow) + ", endpointHigh=" +
                std::to_string(endpointHigh) + ", scale=" +
                std::to_string(mapping.quantizationScale));
      }
      NDArray dequantizedOutput(dequantizedValues.data(), 'c', stagingShape,
                                DataType::FLOAT32, arr->getContext(), false);
      dequantizedOutput.tickWriteHost();
      arr->assign(&dequantizedOutput);
      if (signedPointwise) {
        DSP_DIAG(EXECUTE,
                 "NNAPI_SIGNED_POINTWISE_OUTPUT_DEQUANTIZED seg[%d-%d] "
                 "output=%u source_slot=%d elements=%lld scale=%.8g "
                 "zero_point=%d min=%.8g max=%.8g",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 static_cast<long long>(arr->lengthOf()),
                 mapping.quantizationScale, mapping.quantizationZeroPoint,
                 minimumValue, maximumValue);
      } else {
        DSP_DIAG(EXECUTE,
                 "NNAPI_Q4K_OUTPUT_DEQUANTIZED seg[%d-%d] output=%u "
                 "source_slot=%d elements=%lld scale=%.8g zero_point=%d "
                 "min=%.8g max=%.8g",
                 startSlot, endSlot, idx, mapping.sourceIndex,
                 static_cast<long long>(arr->lengthOf()),
                 mapping.quantizationScale, mapping.quantizationZeroPoint,
                 minimumValue, maximumValue);
      }
    } else {
      NDArray boundOutput(staging.data(), 'c', stagingShape,
                          mapping.bindingDataType, arr->getContext(), false);
      boundOutput.tickWriteHost();
      arr->assign(&boundOutput);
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

  DSP_DIAG(EXECUTE,
           "NNAPI_DEVICE_EXECUTE_DONE device=%s seg[%d-%d] status=%s (0)",
           selectedDeviceName_.empty() ? "nnapi-default" : selectedDeviceName_.c_str(),
           startSlot, endSlot, nnapiStatusName(ANEURALNETWORKS_NO_ERROR));
  DSP_DIAG(EXECUTE, "NNAPI_PHASE execute_done seg[%d-%d]", startSlot, endSlot);
  return Status::OK;
}

// ─── Cache management ───────────────────────────────────────────────────────

void NnapiGraphBackend::invalidateCache() {
  std::lock_guard<std::mutex> lock(cacheMtx_);
  ++cacheGeneration_;
  for (auto& weakArtifact : compiledArtifacts_) {
    if (auto artifact = weakArtifact.lock()) artifact->invalidate();
  }
  compiledArtifacts_.clear();
}

std::vector<CompilationAuditEntry> NnapiGraphBackend::getLastCompilationAudit() const {
  return lastCompilationAudit_;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_NNAPI
