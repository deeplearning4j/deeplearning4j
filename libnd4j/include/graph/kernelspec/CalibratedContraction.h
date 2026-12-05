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

#ifndef LIBND4J_KERNELSPEC_CALIBRATEDCONTRACTION_H
#define LIBND4J_KERNELSPEC_CALIBRATEDCONTRACTION_H

#include <graph/kernelspec/RowDispatch.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// The backend-neutral calibrated quantized contraction: a MATMUL-category row
// whose right operand is an immutable packed block-quantized weight (a GGML
// INT8/UINT8 byte stream, SlotOperand::quantFormat) and whose op carries a
// finalized per-op calibration, lowered as an integer contraction
//   int8 activation (symmetric, activationScale)
//   x int8 per-output-channel symmetric filter (requantized from the packed
//     blocks through the ONE shared GGML decode, helpers::ggmlDequantize)
//   -> int32 accumulator (bias scale activationScale * filterScale[c])
//   -> int8 result (symmetric, outputScale, interior codes +-126).
// Every quantized-delegation consumer (NNAPI CONV_2D/FULLY_CONNECTED, and the
// int8 paths of Vulkan, CUDA, OpenVINO, oneDNN) reads THIS description and
// THESE converted constants; no backend parses the calibration ABI, decodes
// blocks, derives scales or invents bias arithmetic itself. Nothing here is
// keyed by op name: the row is recognized by its MATMUL category and its
// declared packed-weight format (MatmulArgSpec::packedWeightFormatIArg).
namespace sd {
namespace kernelspec {

// ── shared primitives ──────────────────────────────────────────────────────

// Packed geometry of one block of a block-quantized storage: logical
// elements and bytes per block, from the shared GGML decode constants
// (helpers/ggml_qmatmul.h). Unsupported (zeroes) for a format whose geometry
// the shared decode does not publish -- never guessed.
struct QuantBlockGeometry {
  LongType elements = 0;
  LongType bytes = 0;
  bool supported() const { return elements > 0 && bytes > 0; }
};
QuantBlockGeometry quantBlockGeometry(QuantFormat format);

// The GgmlQuantType code of a GGML_* QuantFormat (the inverse of
// quantFormatOfGgml), or -1 for a non-GGML format.
int ggmlCodeOfQuantFormat(QuantFormat format);

// The one fixed CALIBRATED_CONTRACT/1 ContractSignature (INT8/AFFINE_SYMM_I8
// x INT8/AFFINE_SYMM_I8 -> INT32 compute/accumulator -> INT8/AFFINE_SYMM_I8
// result, STORAGE_ROUND): the single source every row description and every
// delegating lane's ProgramApiMapping reads, instead of each restating it.
ContractSignature calibratedContractSignature();

// real = scales[c] * (code - zeroPoint), with c the index along channelAxis
// (-1: one per-tensor scale in scales[0]). Codes outside [quantMin, quantMax]
// are reserved endpoints: a value reaching one is a range violation the
// consumer must reject, never clip.
struct AffineQuantization {
  DataType storage = DataType::UNKNOWN;
  std::vector<float> scales;
  int zeroPoint = 0;
  int channelAxis = -1;
  int quantMin = 0;
  int quantMax = 0;
  bool reserved(LongType code) const { return code < quantMin || code > quantMax; }
};

// The per-tensor symmetric INT8 quantization [-interiorMax, interiorMax], zero
// point 0, one scale: the activation/result form of every calibrated contract
// and the seed of the per-channel filter form.
AffineQuantization symmetricInt8(float scale, int interiorMax);

// A 256-bit content digest (four FNV-1a style 64-bit lanes) for artifact and
// cache identity. A digest match is NOT byte equality: a consumer that reuses
// an artifact compares the retained bytes as well.
struct ContentDigest256 {
  std::array<uint64_t, 4> lanes = {1469598103934665603ULL, 1469598103934665603ULL ^ 0x9e3779b97f4a7c15ULL,
                                   1469598103934665603ULL ^ 0xc2b2ae3d27d4eb4fULL,
                                   1469598103934665603ULL ^ 0x165667b19e3779f9ULL};
  void mix(const void* data, size_t bytes);
  void mixString(const std::string& value);
  template <typename T>
  void mixValue(const T& value) {
    mix(&value, sizeof(value));
  }
  std::string hex() const;
};

// ── calibration ABI ────────────────────────────────────────────────────────

// The finalized per-op calibration ABI the SDX quantization contract writes
// as the op's five string arguments: {abi, sampleCount, datasetSha256,
// activationScale, outputScale} (SdxQuantizationContract.nnapiQ4SArguments).
// The ABI name is historical; its content is backend-neutral.
inline constexpr const char* kCalibratedContractionAbi = "sdx.nnapi.q4.calibration.v1";
inline constexpr int kCalibratedMinimumSamples = 32;
// Symmetric int8 interior bounds: activations/filters use +-127 (-128 is
// reserved); the result uses +-126 so 127 stays an unambiguous device-side
// saturation sentinel (and -127/-128 its mirror).
inline constexpr int kCalibratedSymmetricMax = 127;
inline constexpr int kCalibratedResultInteriorMax = 126;

struct ContractionCalibration {
  std::string reason;
  int sampleCount = 0;
  std::string datasetSha256;
  float activationScale = 0.0f;
  float outputScale = 0.0f;
  bool supported() const { return reason.empty(); }
};
// Parses and validates the five strings: exact ABI, integer sampleCount >=
// kCalibratedMinimumSamples, lowercase 64-hex dataset SHA-256, finite positive
// scales whose int8 envelopes (activationScale*127, outputScale*126) are
// finite and positive. Any defect is a rejection reason, never a default.
ContractionCalibration parseContractionCalibration(const std::vector<std::string>& sArgs);

// ── the contract ───────────────────────────────────────────────────────────

struct CalibratedContractionContract {
  std::string reason;
  // Roles (slot operand ordinals).
  int activationInput = 0;
  int packedWeightInput = 1;
  int resultOutput = 0;
  // Logical presentation: activation [M, K] or [B, S, K] (batch = B, m = S),
  // packed weight logically [N, K] row-major (K contiguous, NOT a dense
  // [K, N] matmul operand), result [M, N] / [B, S, N].
  int rank = 0;
  LongType batch = 1, m = 0, n = 0, k = 0;
  std::vector<LongType> activationShape, resultShape;
  DataType activationType = DataType::UNKNOWN;
  DataType resultType = DataType::UNKNOWN;
  // Immutable packed source.
  QuantFormat weightFormat = QuantFormat::NONE;
  DataType weightContainer = DataType::UNKNOWN;  // INT8 or UINT8 bytes
  QuantBlockGeometry block;
  LongType blocksPerRow = 0, rowBytes = 0, totalBytes = 0;
  // Finalized calibration and the integer boundaries it fixes.
  ContractionCalibration calibration;
  AffineQuantization activation;  // INT8, scale activationScale, zp 0, [-127, 127]
  AffineQuantization result;      // INT8, scale outputScale, zp 0, [-126, 126]
  // The exact integer CONTRACT tuple: INT8/AFFINE_SYMM_I8 x INT8/AFFINE_SYMM_I8,
  // INT32 compute/accumulator, INT8/AFFINE_SYMM_I8 result by STORAGE_ROUND.
  ContractSignature tuple;
  // Exact canonical text of every field above (no hash): the identity a
  // compiled artifact's cache key starts from, before the packed bytes.
  std::string identity;
  bool supported() const { return reason.empty(); }
};

// Describes `dispatch` as a calibrated quantized contraction, or a contract
// whose reason says exactly why it is not one.
CalibratedContractionContract describeCalibratedContraction(const RowDispatch& dispatch);

// The same contract as a central semantic region, "CALIBRATED_CONTRACT/1",
// for ProgramApiMapping selection (resolveProgramRegionMapping): inputs
// {activation, packedWeight}, outputs {result}, attributes
//   logical {rank, batch, m, n, k}, weight_format, weight_container,
//   block {elements, bytes}, blocks_per_row, row_bytes, total_bytes,
//   calibration_abi, sample_count, dataset_sha256,
//   activation_quant / result_quant {storage, zeroPoint, quantMin, quantMax}
//   with activation_scale / output_scale reals, filter_quant
//   {per-output-channel axis 0, symmetric, [-127, 127]}, bias_quant
//   {INT32, scale = activation_scale * filter_scale[c], zero bias},
//   tuple {left, leftQuant, right, rightQuant, compute, accumulator, result,
//   resultQuant}, identity.
// A mapping must project or constrain every one of them.
DispatchProgramMetadata calibratedContractionMetadata(const RowDispatch& dispatch);

// The ONE ordered attribute-name list calibratedContractionMetadata (above)
// publishes for the central CALIBRATED_CONTRACT/1 region: a delegating
// lane's ProgramApiMapping projects each one verbatim (same source and
// target name), in this exact order, from here instead of restating the
// list itself. NnapiKernelExprLane.cpp's nnapiCalibratedCall and
// AclKernelExprLane.cpp's aclPrimitiveMappings both read this.
const std::vector<std::string>& calibratedContractAttributeNames();

// The requantized constants converted from a bound packed weight array
// (CalibratedWeights, convertCalibratedWeights) are in
// graph/dispatch/CalibratedContractionSlot.h.

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CALIBRATEDCONTRACTION_H
