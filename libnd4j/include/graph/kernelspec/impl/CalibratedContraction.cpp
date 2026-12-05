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

#include <graph/kernelspec/CalibratedContraction.h>
#include <ops/declarable/helpers/ggml_qmatmul.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

bool lowercaseSha256(const std::string& value) {
  if (value.size() != 64) return false;
  for (char c : value)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

bool positiveFloat(const std::string& value, float& result) {
  errno = 0;
  char* end = nullptr;
  result = std::strtof(value.c_str(), &end);
  return errno == 0 && end != value.c_str() && end != nullptr && *end == '\0' && std::isfinite(result) &&
         result > 0.0f;
}

// Exact text of a float: its bit pattern, so equal identities mean equal
// scales, not merely equal decimal renderings.
std::string floatBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  std::ostringstream out;
  out << std::hex << std::setw(8) << std::setfill('0') << bits;
  return out.str();
}

ProgramAttribute integers(const char* name, std::vector<LongType> values) {
  ProgramAttribute attribute;
  attribute.name = name;
  attribute.kind = ProgramAttribute::Kind::INTEGERS;
  attribute.integers = std::move(values);
  return attribute;
}

ProgramAttribute reals(const char* name, std::vector<double> values) {
  ProgramAttribute attribute;
  attribute.name = name;
  attribute.kind = ProgramAttribute::Kind::REALS;
  attribute.reals = std::move(values);
  return attribute;
}

ProgramAttribute text(const char* name, std::string value) {
  ProgramAttribute attribute;
  attribute.name = name;
  attribute.kind = ProgramAttribute::Kind::TEXT;
  attribute.text = std::move(value);
  return attribute;
}

std::vector<LongType> quantAttribute(const AffineQuantization& q) {
  return {static_cast<LongType>(q.storage), q.zeroPoint, q.channelAxis, q.quantMin, q.quantMax};
}

}  // namespace

AffineQuantization symmetricInt8(float scale, int interiorMax) {
  AffineQuantization q;
  q.storage = DataType::INT8;
  q.scales = {scale};
  q.zeroPoint = 0;
  q.channelAxis = -1;
  q.quantMin = -interiorMax;
  q.quantMax = interiorMax;
  return q;
}

void ContentDigest256::mix(const void* data, size_t bytes) {
  const auto* values = static_cast<const uint8_t*>(data);
  for (size_t index = 0; index < bytes; ++index) {
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
      lanes[lane] ^= static_cast<uint64_t>(values[index]) + static_cast<uint64_t>(lane * 0x31U);
      lanes[lane] *= 1099511628211ULL + static_cast<uint64_t>(lane * 2U);
    }
  }
}

void ContentDigest256::mixString(const std::string& value) {
  mix(value.data(), value.size());
  const uint8_t terminator = 0xff;
  mix(&terminator, 1);
}

std::string ContentDigest256::hex() const {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (uint64_t lane : lanes) out << std::setw(16) << lane;
  return out.str();
}

int ggmlCodeOfQuantFormat(QuantFormat format) {
  if (format == QuantFormat::NONE) return -1;
  // Search the one published mapping instead of restating its arithmetic.
  for (LongType code = 0; code < static_cast<LongType>(kQuantFormatCount); ++code)
    if (quantFormatOfGgml(code) == format) return static_cast<int>(code);
  return -1;
}

QuantBlockGeometry quantBlockGeometry(QuantFormat format) {
  QuantBlockGeometry geometry;
  const int code = ggmlCodeOfQuantFormat(format);
  if (code < 0) return geometry;
  const int bytes = ops::helpers::ggmlQMatMulBytesPerBlock(code);
  const int elements = ops::helpers::ggmlQMatMulElemsPerBlock(code);
  if (bytes <= 0 || elements <= 0) return geometry;
  geometry.bytes = bytes;
  geometry.elements = elements;
  return geometry;
}

ContractSignature calibratedContractSignature() {
  // The one fixed CALIBRATED_CONTRACT/1 tuple: INT8/AFFINE_SYMM_I8 x
  // INT8/AFFINE_SYMM_I8, INT32 compute/accumulator, INT8/AFFINE_SYMM_I8
  // result by STORAGE_ROUND (CalibratedContractionContract::tuple's own doc
  // comment, CalibratedContraction.h). Every row's description
  // (describeCalibratedContraction below) and every lane's ProgramApiMapping
  // that delegates this region (NnapiKernelExprLane.cpp's nnapiApiMappings,
  // AclKernelExprLane.cpp's aclPrimitiveMappings) read this one function
  // instead of each restating the tuple -- it never varies by row or lane.
  ContractSignature tuple;
  tuple.left = tuple.right = tuple.result = DataType::INT8;
  tuple.leftQuant = tuple.rightQuant = tuple.resultQuant = QuantFormat::AFFINE_SYMM_I8;
  tuple.compute = tuple.accumulator = DataType::INT32;
  tuple.association = MatmulProgramKind::TILED_DOT;
  tuple.rounding = ContractRounding::NATIVE_DOT;
  tuple.narrowing = ContractNarrowing::STORAGE_ROUND;
  tuple.fusedMultiplyAdd = true;
  return tuple;
}

ContractionCalibration parseContractionCalibration(const std::vector<std::string>& sArgs) {
  ContractionCalibration c;
  if (sArgs.size() != 5) {
    c.reason = "a calibrated contraction requires the five finalized calibration string arguments";
    return c;
  }
  if (sArgs[0] != kCalibratedContractionAbi) {
    c.reason = "calibrated contraction metadata ABI is missing or unsupported";
    return c;
  }
  errno = 0;
  char* end = nullptr;
  const long samples = std::strtol(sArgs[1].c_str(), &end, 10);
  if (errno != 0 || end == sArgs[1].c_str() || end == nullptr || *end != '\0' || samples < kCalibratedMinimumSamples ||
      samples > std::numeric_limits<int>::max()) {
    c.reason = "calibration sample count must be an integer of at least 32";
    return c;
  }
  if (!lowercaseSha256(sArgs[2])) {
    c.reason = "calibration dataset digest must be a lowercase SHA-256";
    return c;
  }
  float activationScale = 0.0f, outputScale = 0.0f;
  if (!positiveFloat(sArgs[3], activationScale) || !positiveFloat(sArgs[4], outputScale)) {
    c.reason = "finalized activation/output scales must be finite and positive";
    return c;
  }
  const float activationEnvelope = activationScale * static_cast<float>(kCalibratedSymmetricMax);
  const float outputEnvelope = outputScale * static_cast<float>(kCalibratedResultInteriorMax);
  if (!std::isfinite(activationEnvelope) || activationEnvelope <= 0.0f || !std::isfinite(outputEnvelope) ||
      outputEnvelope <= 0.0f) {
    c.reason = "finalized calibration scales overflow their int8 envelopes";
    return c;
  }
  c.sampleCount = static_cast<int>(samples);
  c.datasetSha256 = sArgs[2];
  c.activationScale = activationScale;
  c.outputScale = outputScale;
  return c;
}

CalibratedContractionContract describeCalibratedContraction(const RowDispatch& dispatch) {
  CalibratedContractionContract c;
  const KernelSpec* row = dispatch.row;
  if (row == nullptr || row->category != KernelCategory::MATMUL || row->matmulArgs.packedWeightFormatIArg < 0) {
    c.reason = "not a MATMUL row with a declared packed-weight format";
    return c;
  }
  const auto& inputs = dispatch.slot.inputs;
  const auto& outputs = dispatch.slot.outputs;
  if (inputs.size() != 2 || outputs.size() != 1) {
    c.reason = "a calibrated contraction reads exactly an activation and a packed weight into one result";
    return c;
  }
  const SlotOperand& activation = inputs[static_cast<size_t>(c.activationInput)];
  const SlotOperand& weight = inputs[static_cast<size_t>(c.packedWeightInput)];
  const SlotOperand& result = outputs[static_cast<size_t>(c.resultOutput)];
  if (activation.quantFormat != QuantFormat::NONE || result.quantFormat != QuantFormat::NONE) {
    c.reason = "calibrated contraction activation and result must be dense floating tensors";
    return c;
  }
  // The activation is quantized and the result dequantized in FLOAT32 against the FLOAT32 calibration scales, so
  // both are dense floats an expression holds in FLOAT32: FLOAT32 itself and the 16-bit floats that widen to it.
  // A lane that cannot spell one of them declines it from its own storage table.
  const auto heldAsFloat32 = [](DataType type) {
    return floatAccumulatorOf(type, FloatAccumulatorPolicy::WIDEN_HALF_BF16) == DataType::FLOAT32;
  };
  if (!heldAsFloat32(activation.type)) {
    c.reason = "calibrated contraction activation must be a dense float held in FLOAT32";
    return c;
  }
  if (!heldAsFloat32(result.type)) {
    c.reason = "calibrated contraction result must be a dense float held in FLOAT32";
    return c;
  }
  if (weight.type != DataType::INT8 && weight.type != DataType::UINT8) {
    c.reason = "packed weight must keep its INT8/UINT8 byte storage";
    return c;
  }
  c.weightFormat = weight.quantFormat;
  c.weightContainer = weight.type;
  c.block = quantBlockGeometry(weight.quantFormat);
  if (!c.block.supported()) {
    c.reason = std::string("packed weight format ") + quantFormatName(weight.quantFormat) +
               " has no shared block geometry";
    return c;
  }
  c.rank = static_cast<int>(activation.shape.size());
  if ((c.rank != 2 && c.rank != 3) || result.shape.size() != activation.shape.size()) {
    c.reason = "calibrated contraction activation/result must both be rank 2 or rank 3";
    return c;
  }
  c.activationShape = activation.shape;
  c.resultShape = result.shape;
  c.activationType = activation.type;
  c.resultType = result.type;
  c.k = activation.shape.back();
  c.n = result.shape.back();
  c.m = activation.shape[static_cast<size_t>(c.rank - 2)];
  c.batch = c.rank == 3 ? activation.shape.front() : 1;
  for (int axis = 0; axis + 1 < c.rank; ++axis)
    if (result.shape[static_cast<size_t>(axis)] != activation.shape[static_cast<size_t>(axis)]) {
      c.reason = "calibrated contraction result leading axes differ from the activation's";
      return c;
    }
  if (c.k <= 0 || c.n <= 0 || c.m <= 0 || c.batch <= 0 || c.k % c.block.elements != 0) {
    c.reason = "calibrated contraction K must be a positive multiple of the packed block size";
    return c;
  }
  c.blocksPerRow = c.k / c.block.elements;
  if (c.blocksPerRow > std::numeric_limits<LongType>::max() / c.block.bytes ||
      c.n > std::numeric_limits<LongType>::max() / (c.blocksPerRow * c.block.bytes)) {
    c.reason = "calibrated contraction packed byte count overflows";
    return c;
  }
  c.rowBytes = c.blocksPerRow * c.block.bytes;
  c.totalBytes = c.n * c.rowBytes;
  if (weight.elements() != c.totalBytes) {
    c.reason = "packed weight byte count differs from N * (K / block elements) * block bytes";
    return c;
  }
  c.calibration = parseContractionCalibration(dispatch.slot.sArgs);
  if (!c.calibration.supported()) {
    c.reason = c.calibration.reason;
    return c;
  }
  c.activation = symmetricInt8(c.calibration.activationScale, kCalibratedSymmetricMax);
  c.result = symmetricInt8(c.calibration.outputScale, kCalibratedResultInteriorMax);
  c.tuple = calibratedContractSignature();
  const std::string defect = contractSignatureDefect(c.tuple);
  if (!defect.empty()) {
    c.reason = defect;
    return c;
  }
  std::ostringstream id;
  id << "CALIBRATED_CONTRACT/1;" << kCalibratedContractionAbi << ";rank=" << c.rank << ";b=" << c.batch
     << ";m=" << c.m << ";n=" << c.n << ";k=" << c.k << ";act=" << static_cast<int>(c.activationType)
     << ";res=" << static_cast<int>(c.resultType) << ";fmt=" << quantFormatName(c.weightFormat)
     << ";container=" << static_cast<int>(c.weightContainer) << ";block=" << c.block.elements << '/'
     << c.block.bytes << ";bytes=" << c.totalBytes << ";samples=" << c.calibration.sampleCount
     << ";dataset=" << c.calibration.datasetSha256 << ";as=" << floatBits(c.calibration.activationScale)
     << ";os=" << floatBits(c.calibration.outputScale) << ";range=" << kCalibratedSymmetricMax << '/'
     << kCalibratedResultInteriorMax;
  c.identity = id.str();
  return c;
}

// Must list the same names, in the same order, as the region.attributes
// entries calibratedContractionMetadata builds immediately below; keep the
// two in sync if either changes.
const std::vector<std::string>& calibratedContractAttributeNames() {
  static const std::vector<std::string> names = {
      "logical",        "weight_layout",    "weight_format", "weight_container", "block",
      "blocks_per_row",  "row_bytes",       "total_bytes",   "calibration_abi",  "sample_count",
      "dataset_sha256", "activation_scale", "output_scale",  "activation_quant", "result_quant",
      "filter_quant",   "filter_scale",     "bias_quant",    "decode",           "tuple",
      "identity"};
  return names;
}

DispatchProgramMetadata calibratedContractionMetadata(const RowDispatch& dispatch) {
  DispatchProgramMetadata region;
  const CalibratedContractionContract c = describeCalibratedContraction(dispatch);
  if (!c.supported()) {
    region.reason = c.reason;
    return region;
  }
  region.semantic = "CALIBRATED_CONTRACT/1";
  region.inputs = {c.activationInput, c.packedWeightInput};
  region.outputs = {c.resultOutput};
  AffineQuantization filter = symmetricInt8(0.0f, kCalibratedSymmetricMax);
  filter.channelAxis = 0;
  filter.scales.clear();
  region.attributes = {
      integers("logical", {c.rank, c.batch, c.m, c.n, c.k}),
      integers("weight_layout", {/*[N, K] row-major*/ 0}),
      text("weight_format", quantFormatName(c.weightFormat)),
      integers("weight_container", {static_cast<LongType>(c.weightContainer)}),
      integers("block", {c.block.elements, c.block.bytes}),
      integers("blocks_per_row", {c.blocksPerRow}),
      integers("row_bytes", {c.rowBytes}),
      integers("total_bytes", {c.totalBytes}),
      text("calibration_abi", kCalibratedContractionAbi),
      integers("sample_count", {c.calibration.sampleCount}),
      text("dataset_sha256", c.calibration.datasetSha256),
      reals("activation_scale", {static_cast<double>(c.calibration.activationScale)}),
      reals("output_scale", {static_cast<double>(c.calibration.outputScale)}),
      integers("activation_quant", quantAttribute(c.activation)),
      integers("result_quant", quantAttribute(c.result)),
      integers("filter_quant", quantAttribute(filter)),
      text("filter_scale", "symmetric_abs_max_per_output_channel/1"),
      text("bias_quant", "int32_scale_activation_times_filter_channel_zero_bias/1"),
      text("decode", "shared_ggml_dequantize_then_round_half_away_clamp/1"),
      integers("tuple", {static_cast<LongType>(c.tuple.left), static_cast<LongType>(c.tuple.leftQuant),
                         static_cast<LongType>(c.tuple.right), static_cast<LongType>(c.tuple.rightQuant),
                         static_cast<LongType>(c.tuple.compute), static_cast<LongType>(c.tuple.accumulator),
                         static_cast<LongType>(c.tuple.result), static_cast<LongType>(c.tuple.resultQuant)}),
      text("identity", c.identity)};
  return region;
}

}  // namespace kernelspec
}  // namespace sd
