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

#ifndef LIBND4J_PER_TOKEN_QUANT_H
#define LIBND4J_PER_TOKEN_QUANT_H

#include <array/NDArray.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/reproducible_math.h>
#include <system/common.h>
#include <types/float8.h>

namespace sd {
namespace ops {
namespace helpers {

// Canonical symmetric INT8 quantization policy shared by eager quantizers and
// compiled backends. The range is a storage-format property, never a
// model/calibration parameter.
static constexpr float SYMMETRIC_INT8_QUANT_MAX = 127.0f;

// absMax / 127, or 1 for an all-zero row. A NaN absolute maximum (ADR-0182 NaN-first, abs_max_fold.h) is no zero row:
// it propagates into the scale, so the codes follow from it as for the FP8 and KV scales.
static SD_HOST_DEVICE SD_INLINE float symmetricInt8ScaleFromAbsMax(
    float absoluteMaximum) {
  return sd::math::sd_isnan<float>(absoluteMaximum) || absoluteMaximum > 0.0f
             ? absoluteMaximum / SYMMETRIC_INT8_QUANT_MAX
             : 1.0f;
}

// The rounded code goes through sd_cast, the saturating float -> integer conversion (NaN -> 0): the clamp lets a NaN
// through, and static_cast of a NaN to an integer is undefined.
static SD_HOST_DEVICE SD_INLINE int8_t quantizeSymmetricInt8(
    float value, float scale) {
  float scaled = value / scale;
  scaled = sd::math::sd_max<float>(
      -SYMMETRIC_INT8_QUANT_MAX,
      sd::math::sd_min<float>(SYMMETRIC_INT8_QUANT_MAX, scaled));
  return sd::sd_cast<float, int8_t>(sd::math::sd_round<float, float>(scaled));
}

// FP8 codes of fp8_quantize/fp8_dequantize, reused by the FP8 formats of
// kv_cache_quantize/kv_cache_dequantize.
//
// The INT8 tensor of an FP8 format holds real FP8 bytes. For one row (or one
// group of a row) whose absolute maximum is A:
//   scale = A / FP8_MAX              FP8_MAX is the format's largest finite value
//                                    (448 for E4M3, 57344 for E5M2); 1 when that
//                                    is 0 (an all-zero row or group)
//   code  = FP8 encoding of x/scale  round to nearest even, saturating to
//                                    +-FP8_MAX (cvt.rn.satfinite); the raw byte
//   x'    = decode(code) * scale
// Every step is one IEEE-754 binary32 operation (reproducible:: pins the rounding
// of the division and the product on every backend, as modelopt_linear.h does) or
// the saturating conversion of types/float8.h, in this order on the CPU and the
// CUDA helpers alike, so both backends write the same bytes and the same scales.

// The fp8Format value of fp8_quantize's third integer argument.
static constexpr int FP8_QUANT_FORMAT_E4M3 = 0;
static constexpr int FP8_QUANT_FORMAT_E5M2 = 1;

// The largest finite value of each format.
static constexpr float FP8_E4M3_QUANT_MAX = 448.0f;
static constexpr float FP8_E5M2_QUANT_MAX = 57344.0f;

static SD_HOST_DEVICE SD_INLINE bool isFp8QuantFormat(int fp8Format) {
  return fp8Format == FP8_QUANT_FORMAT_E4M3 || fp8Format == FP8_QUANT_FORMAT_E5M2;
}

static SD_HOST_DEVICE SD_INLINE float fp8QuantMax(int fp8Format) {
  if (fp8Format == FP8_QUANT_FORMAT_E5M2) return FP8_E5M2_QUANT_MAX;
  return FP8_E4M3_QUANT_MAX;
}

// The scale of a row/group with absolute maximum `absoluteMaximum`: absoluteMaximum / FP8_MAX, or 1 for an
// all-zero row/group (also when that quotient underflows to 0, which would turn x / scale into a division by zero).
static SD_HOST_DEVICE SD_INLINE float fp8ScaleFromAbsMax(float absoluteMaximum, int fp8Format) {
  const float scale = reproducible::divide<float>(absoluteMaximum, fp8QuantMax(fp8Format));
  return scale == 0.0f ? 1.0f : scale;
}

// The FP8 byte of value / scale, stored in an INT8 element.
static SD_HOST_DEVICE SD_INLINE int8_t quantizeFp8(float value, float scale, int fp8Format) {
  const float scaled = reproducible::divide<float>(value, scale);
  unsigned char code;
  if (fp8Format == FP8_QUANT_FORMAT_E5M2) {
    code = sd::math::sd_saturate<float, float8_e5m2>(scaled).data.x;
  } else {
    code = sd::math::sd_saturate<float, float8_e4m3>(scaled).data.x;
  }
  return static_cast<int8_t>(code);
}

// decode(code) * scale in AccT: every FP8 value is exact in float, so the one product is the only rounding.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE AccT dequantizeFp8(int8_t code, float scale, int fp8Format) {
  const unsigned char bits = static_cast<unsigned char>(code);
  float decoded;
  if (fp8Format == FP8_QUANT_FORMAT_E5M2) {
    decoded = static_cast<float>(float8_e5m2(quarter_e5m2{bits}));
  } else {
    decoded = static_cast<float>(float8_e4m3(quarter_e4m3{bits}));
  }
  return reproducible::multiply<AccT>(static_cast<AccT>(decoded), static_cast<AccT>(scale));
}

/**
 * Per-token FP8 quantization for activations.
 *
 * For each token (row), computes (the FP8 codes are defined above):
 *   scale[row]     = max(|row_values|) / fp8_max, 1 for an all-zero row
 *   quantized[row] = FP8 code of row_values / scale[row]
 *
 * This is the companion kernel to FP8 GEMM: quantize activations on-the-fly
 * before each matmul for W8A8/FP8 inference pipelines.
 *
 * @param input      [numTokens, hiddenDim] float/half/bf16 activations
 * @param quantized  [numTokens, hiddenDim] output FP8 codes (stored as int8 bytes)
 * @param scales     [numTokens] output per-token scale factors (float32)
 * @param fp8Format  FP8_QUANT_FORMAT_E4M3 (0, default) or FP8_QUANT_FORMAT_E5M2 (1)
 */
SD_LIB_HIDDEN void perTokenQuantFp8(LaunchContext* context,
                                     NDArray* input,
                                     NDArray* quantized,
                                     NDArray* scales,
                                     int fp8Format = FP8_QUANT_FORMAT_E4M3);

/**
 * Per-token FP8 dequantization.
 *
 * output[row] = decode(quantized[row]) * scale[row]
 *
 * @param quantized  [numTokens, hiddenDim] FP8 codes (stored as int8 bytes)
 * @param scales     [numTokens] per-token scale factors (float32), or [1] for one scale of every row
 * @param output     [numTokens, hiddenDim] output float/half/bf16
 * @param fp8Format  the format of the codes: FP8_QUANT_FORMAT_E4M3 (0, default) or FP8_QUANT_FORMAT_E5M2 (1)
 */
SD_LIB_HIDDEN void perTokenDequantFp8(LaunchContext* context,
                                       NDArray* quantized,
                                       NDArray* scales,
                                       NDArray* output,
                                       int fp8Format = FP8_QUANT_FORMAT_E4M3);

/**
 * Per-token group quantization (INT8 or FP8).
 *
 * Divides the hidden dimension into groups of groupSize elements.
 * For each (token, group), computes an independent scale factor and quantizes.
 *
 * @param input      [numTokens, hiddenDim] input activations
 * @param quantized  [numTokens, hiddenDim] output quantized values (int8; the FP8 bytes with useFp8)
 * @param scales     [numTokens, numGroups] per-token-per-group scales (float32)
 * @param groupSize  number of elements per quantization group
 * @param useFp8     if true, quantize to the FP8 format fp8Format; otherwise to symmetric INT8
 * @param fp8Format  FP8_QUANT_FORMAT_E4M3 (0, default) or FP8_QUANT_FORMAT_E5M2 (1); unused without useFp8
 */
SD_LIB_HIDDEN void perTokenGroupQuant(LaunchContext* context,
                                       NDArray* input,
                                       NDArray* quantized,
                                       NDArray* scales,
                                       int groupSize,
                                       bool useFp8,
                                       int fp8Format = FP8_QUANT_FORMAT_E4M3);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_PER_TOKEN_QUANT_H
