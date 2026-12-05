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

#ifndef LIBND4J_WEIGHT_DEQUANT_H
#define LIBND4J_WEIGHT_DEQUANT_H

#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <helpers/ShapeUtils.h>
#include <system/common.h>

#include <string>

namespace sd {
namespace ops {
namespace helpers {

/**
 * AWQ-style group dequantization of packed low-bit weights.
 *
 * AWQ (Activation-aware Weight Quantization) stores each weight as a
 * numBits-wide unsigned code with a per-group scale and zero point:
 *   output[n, k] = (code(n, k) - zero[n, k / groupSize]) * scale[n, k / groupSize]
 *
 * The packed weights come in one of two layouts, selected by their data type:
 *  - one-byte integer codes: each byte holds 8 / numBits codes along k. Code j of byte (n, c) is element
 *    k = c * (8 / numBits) + j and sits in bits [j * numBits, (j + 1) * numBits).
 *  - 4-byte integer words (INT32 or UINT32), the AutoAWQ GEMM layout (numBits must be 4): each word holds eight
 *    4-bit codes of eight consecutive output channels n = 8 * c .. 8 * c + 7 for one input feature k, in AutoAWQ's
 *    order (see awqWordNibble). These words are [inFeatures, outFeatures / 8], as AutoAWQ stores them, not
 *    transposed.
 * Zero points are in code units; without them the zero point is the middle of
 * the code range, 2^(numBits - 1). Beside word-packed weights the zero points may also be AutoAWQ's own qzeros:
 * words of the same layout and order, [numGroups, outFeatures / 8]. Every operand is addressed through its
 * strides, so transposed views need no copy. Values are computed in the
 * aggregate type of the output.
 *
 * @param context       launch context
 * @param packedWeights one-byte integer codes [outFeatures, ceil(inFeatures * numBits / 8)], or INT32/UINT32 AutoAWQ
 *                      words [inFeatures, outFeatures / 8]
 * @param scales        [outFeatures, numGroups] floating per-group scales
 * @param zeros         per-group zero points (may be nullptr): [outFeatures, numGroups] of scales' type, or, beside
 *                      INT32/UINT32 packed weights, AutoAWQ words [numGroups, outFeatures / 8]
 * @param output        [outFeatures, inFeatures] floating dequantized weights
 * @param groupSize     input features per group
 * @param numBits       bits per code: 1, 2, 4 or 8 (4 for AutoAWQ words)
 */
SD_LIB_HIDDEN void awqDequantize(LaunchContext* context,
                                  NDArray* packedWeights,
                                  NDArray* scales,
                                  NDArray* zeros,
                                  NDArray* output,
                                  int groupSize,
                                  int numBits);

// Code slot of a packed byte: bits [slot * numBits, (slot + 1) * numBits).
SD_HOST_DEVICE SD_INLINE int awqCode(uint8_t packed, int slot, int numBits) {
  return (packed >> (slot * numBits)) & ((1 << numBits) - 1);
}

// AutoAWQ GEMM packing (awq/utils/packing_utils.py and WQLinear_GEMM.from_linear): a 32-bit word holds the eight 4-bit
// codes of eight consecutive output channels, but not in channel order. pack_awq stores channel order_map[i] in nibble i
// (bits [4 * i, 4 * i + 4)) with order_map = AWQ_ORDER = {0, 2, 4, 6, 1, 3, 5, 7}, and unpack_awq followed by
// reverse_awq_order reads it back with AWQ_REVERSE_ORDER = {0, 4, 1, 5, 2, 6, 3, 7}: channel j of the word sits in nibble
// AWQ_REVERSE_ORDER[j], which is ((j & 1) << 2) | (j >> 1) for j in [0, 8).
SD_HOST_DEVICE SD_INLINE int awqWordNibble(int channelInWord) {
  return ((channelInWord & 1) << 2) | (channelInWord >> 1);
}

// The 4-bit code of output channel `channelInWord` (output channel % 8) in an AutoAWQ word.
SD_HOST_DEVICE SD_INLINE int awqWordCode(uint32_t word, int channelInWord) {
  return static_cast<int>((word >> (4 * awqWordNibble(channelInWord))) & 0xFu);
}

// True for an array of 4-byte integer words (INT32 or UINT32): the AutoAWQ GEMM layout of packed weights and zeros.
SD_INLINE bool awqIsWordPacked(NDArray* array) {
  return DataTypeUtils::isZ(array->dataType()) && array->sizeOfT() == 4;
}

// Checks the operands of awqDequantize against the layout documented above.
SD_INLINE void awqDequantizeCheck(NDArray* packedWeights, NDArray* scales, NDArray* zeros, NDArray* output,
                                  int groupSize, int numBits) {
  // 4-byte integer words are the AutoAWQ GEMM layout, anything else the one-byte codes
  const bool words = awqIsWordPacked(packedWeights);
  if (numBits <= 0 || 8 % numBits != 0 || groupSize <= 0 || (words && numBits != 4)) {
    const std::string message =
        "awqDequantize: numBits must divide 8 (and be 4 for INT32 AutoAWQ words) and groupSize must be positive, got "
        "numBits " +
        std::to_string(numBits) + " and groupSize " + std::to_string(groupSize);
    THROW_EXCEPTION(message.c_str());
  }
  if (!words && (!DataTypeUtils::isZ(packedWeights->dataType()) || packedWeights->sizeOfT() != 1)) {
    const std::string message =
        "awqDequantize: packed weights must hold one-byte integer codes or INT32 AutoAWQ words, got " +
        DataTypeUtils::asString(packedWeights->dataType());
    THROW_EXCEPTION(message.c_str());
  }
  // Zero points: of the scales' type, or AutoAWQ words beside word-packed weights
  const bool zeroWords = zeros != nullptr && awqIsWordPacked(zeros);
  if (!DataTypeUtils::isR(scales->dataType()) || !DataTypeUtils::isR(output->dataType()) ||
      (zeros != nullptr && (zeroWords ? !words : zeros->dataType() != scales->dataType()))) {
    const std::string message =
        "awqDequantize: scales and output must be floating and zeros of the scales' type (or INT32 AutoAWQ words "
        "beside INT32 packed weights), got " +
        DataTypeUtils::asString(scales->dataType()) + ", " + DataTypeUtils::asString(output->dataType()) +
        (zeros != nullptr ? " and " + DataTypeUtils::asString(zeros->dataType()) : "");
    THROW_EXCEPTION(message.c_str());
  }
  const int codesPerByte = 8 / numBits;
  bool consistent = packedWeights->rankOf() == 2 && scales->rankOf() == 2 && output->rankOf() == 2;
  if (consistent) {
    const LongType outFeatures = output->sizeAt(0);
    const LongType inFeatures = output->sizeAt(1);
    const LongType numGroups = (inFeatures + groupSize - 1) / groupSize;
    consistent = scales->sizeAt(0) == outFeatures && scales->sizeAt(1) == numGroups;
    if (words) {
      // [inFeatures, outFeatures / 8]: a word holds eight whole output channels
      consistent = consistent && outFeatures % 8 == 0 && packedWeights->sizeAt(0) == inFeatures &&
                   packedWeights->sizeAt(1) == outFeatures / 8;
    } else {
      consistent = consistent && packedWeights->sizeAt(0) == outFeatures &&
                   packedWeights->sizeAt(1) == (inFeatures + codesPerByte - 1) / codesPerByte;
    }
    if (consistent && zeros != nullptr) {
      consistent = zeroWords ? (zeros->rankOf() == 2 && zeros->sizeAt(0) == numGroups && zeros->sizeAt(1) == outFeatures / 8)
                             : zeros->isSameShape(scales);
    }
  }
  if (!consistent) {
    const std::string message = "awqDequantize: inconsistent shapes: packed " + ShapeUtils::shapeAsString(packedWeights) +
                                ", scales " + ShapeUtils::shapeAsString(scales) +
                                (zeros != nullptr ? ", zeros " + ShapeUtils::shapeAsString(zeros) : "") + ", output " +
                                ShapeUtils::shapeAsString(output) + " for numBits " + std::to_string(numBits) +
                                " and groupSize " + std::to_string(groupSize);
    THROW_EXCEPTION(message.c_str());
  }
}

/**
 * GPTQ-style INT4 dequantization with permutation.
 *
 * GPTQ (Generative Pre-Training Quantization) uses INT4 with per-group
 * quantization and an optional column permutation (g_idx) that maps each
 * input column to its quantization group.
 *
 *   weight_fp = (packed_int4 - zero[g_idx[col]]) * scale[g_idx[col]]
 *
 * @param context       launch context
 * @param packedWeights [outFeatures, inFeatures / 2] packed INT4 pairs (uint8)
 * @param scales        [numGroups, outFeatures] per-group scales
 * @param zeros         [numGroups, outFeatures / 8] packed zero-points
 * @param gIdx          [inFeatures] group index mapping (may be nullptr for sequential)
 * @param output        [outFeatures, inFeatures] dequantized output
 * @param groupSize     elements per group (typically 128)
 * @param bits          quantization bits (4 or 8)
 */
SD_LIB_HIDDEN void gptqDequantize(LaunchContext* context,
                                   NDArray* packedWeights,
                                   NDArray* scales,
                                   NDArray* zeros,
                                   NDArray* gIdx,
                                   NDArray* output,
                                   int groupSize,
                                   int bits);

/**
 * INT4 x floating fused dequantize + GEMM (the marlinGemm helper's implemented contract).
 *
 * output = input @ dequant(packedWeights, scales)^T with
 *   dequant(packedWeights, scales)[k, n] = (nibble(k, n) - 8) * scale(k / groupSize, n)
 *
 * The packed weights hold one 4-bit code per element, row-major along (k, n): the byte at flat
 * (k * N + n) / 2 holds the code of element (k, n) in its low nibble when k * N + n is even and its high
 * nibble when odd; codes are unsigned and the zero point is the code range's middle, 8. This is the layout
 * both implementations (the CPU reference and the CUDA dequantize kernel) read; the Marlin kernel's own
 * pre-permuted tile format is a different layout, served by ADR-0123's tensor-core mainloop instead.
 *
 * @param context       launch context
 * @param input         [M, K] floating activations (FLOAT32 on CPU; FLOAT32 or HALF on CUDA)
 * @param marlinWeights [K, N / 2] uint8 nibble-packed INT4 codes (K * N / 2 bytes, N even)
 * @param scales        [numGroups, N] of the input's type, per-group scale factors (numGroups = ceil(K / groupSize),
 *                      one group when groupSize <= 0)
 * @param output        [M, N] of the input's type
 * @param workspace     unused by both implementations (kept in the signature; pass nullptr)
 * @param groupSize     elements per quantization group (<= 0 for one per-channel group)
 *
 * Accumulation is FP32 on CUDA (CUBLAS_COMPUTE_32F) and FP32 on the CPU reference.
 */
SD_LIB_HIDDEN void marlinGemm(LaunchContext* context,
                                NDArray* input,
                                NDArray* marlinWeights,
                                NDArray* scales,
                                NDArray* output,
                                NDArray* workspace,
                                int groupSize);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_WEIGHT_DEQUANT_H
