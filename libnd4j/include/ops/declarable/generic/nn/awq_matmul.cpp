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

//
// awq_matmul - matmul with AWQ group-quantized weights
//
// Y = X @ W + bias for a weight W [K, N] whose numBits-wide unsigned codes are packed in one of two layouts, selected by
// the data type of the packed weights:
//  - one-byte integer codes, packed along K: byte (c, n) of the packed weights [ceil(K * numBits / 8), N] holds the codes
//    of rows c * (8 / numBits) + j in bits [j * numBits, (j + 1) * numBits).
//  - 4-byte integer words (INT32 or UINT32), the AutoAWQ GEMM layout, numBits = 4: the packed weights [K, N / 8] hold in
//    word (k, c) the codes of the eight output channels 8 * c .. 8 * c + 7 of row k, in AutoAWQ's nibble order (channel j
//    of a word in nibble {0, 4, 1, 5, 2, 6, 3, 7}[j], awqWordNibble in helpers/weight_dequant.h), so a checkpoint's qweight
//    feeds in as stored. N is a multiple of 8.
// Rows group by groupSize, and each group dequantizes by its scale and zero point per output channel:
//   W[k, n] = (code(k, n) - zeros[k / groupSize, n]) * scales[k / groupSize, n]
// Without zeros the zero point is the middle of the code range, 2^(numBits - 1). The zeros may hold any floating type,
// [groups, N]: they convert to the scales' type, in which the group dequantization reads them. Beside INT32/UINT32
// packed weights they may instead be AutoAWQ's qzeros: words [groups, N / 8] in the same layout and nibble order.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_awq_matmul)
#include <helpers/ConstantShapeHelper.h>
#include <helpers/MmulHelper.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/int8_gemm.h>
#include <ops/declarable/helpers/weight_dequant.h>
#include <ops/op_types.h>

#include <vector>

namespace sd {
namespace ops {

// W dequantizes in the aggregate type of the output, where the scaled GEMM
// accumulates, so each weight rounds once. The dequantization writes W as
// [N, K]. It reads one-byte packed weights, scales and floating zeros as [N, ...]
// transposed views, which it addresses through their strides; AutoAWQ words (the
// packed weights [K, N / 8] and the zero words [groups, N / 8]) are read as stored.
template <typename Z>
static void awqMatmul_(LaunchContext* context, NDArray* input, NDArray* packed, NDArray* scales, NDArray* zeros,
                       NDArray* bias, NDArray* output, int groupSize, int numBits) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  std::vector<LongType> transpose = {1, 0};
  const bool words = helpers::awqIsWordPacked(packed);
  const bool zeroWords = zeros != nullptr && helpers::awqIsWordPacked(zeros);
  NDArray* packedT = words ? nullptr : packed->permute(transpose, false, false);
  NDArray* scalesT = scales->permute(transpose, false, false);
  NDArray* zerosT = zeros != nullptr && !zeroWords ? zeros->permute(transpose, false, false) : nullptr;
  std::vector<LongType> weightShape = {scales->sizeAt(1), input->sizeAt(-1)};
  auto* weight = new NDArray('c', weightShape, DataTypeUtils::fromT<AccT>(), context);
  helpers::awqDequantize(context, words ? packed : packedT, scalesT, zeroWords ? zeros : zerosT, weight, groupSize,
                         numBits);
  delete packedT;
  delete scalesT;
  delete zerosT;
  helpers::scaledGemm(context, input, weight, nullptr, nullptr, bias, output, false, true);
  MmulHelper::deleteTemporary(weight);
}

CUSTOM_OP_IMPL(awq_matmul, 3, 1, false, 0, 0) {
  const int width = block.width();
  REQUIRE_TRUE(width <= 5, 0,
               "awq_matmul: expected X, the packed weights, the scales, optional zeros and an optional bias, got %i "
               "inputs",
               width);
  auto input = INPUT_VARIABLE(0);
  auto packed = INPUT_VARIABLE(1);
  auto scales = INPUT_VARIABLE(2);
  // Empty zeros or bias inputs stand for absent ones.
  auto zeros = width > 3 && !INPUT_VARIABLE(3)->isEmpty() ? INPUT_VARIABLE(3) : nullptr;
  auto bias = width > 4 && !INPUT_VARIABLE(4)->isEmpty() ? INPUT_VARIABLE(4) : nullptr;
  auto output = OUTPUT_VARIABLE(0);
  const int groupSize = static_cast<int>(INT_ARG_OR(0, 128));
  const int numBits = static_cast<int>(INT_ARG_OR(1, 4));

  REQUIRE_TRUE(numBits > 0 && 8 % numBits == 0, 0, "awq_matmul: numBits must be 1, 2, 4 or 8, got %i", numBits);
  REQUIRE_TRUE(groupSize > 0, 0, "awq_matmul: groupSize must be positive, got %i", groupSize);
  // 4-byte integer words are the AutoAWQ GEMM layout; every other packed type must be one-byte codes
  const bool words = helpers::awqIsWordPacked(packed);
  REQUIRE_TRUE(words || (DataTypeUtils::isZ(packed->dataType()) && packed->sizeOfT() == 1), 0,
               "awq_matmul: the packed weights must hold one-byte integer codes or INT32 AutoAWQ words, got %s",
               DataTypeUtils::asString(packed->dataType()).c_str());
  REQUIRE_TRUE(!words || numBits == 4, 0,
               "awq_matmul: INT32 packed weights are AutoAWQ words of eight 4-bit codes, so numBits must be 4, got %i",
               numBits);
  REQUIRE_TRUE(input->rankOf() >= 1, 0, "awq_matmul: X must have at least one axis");
  REQUIRE_TRUE(packed->rankOf() == 2 && scales->rankOf() == 2, 0,
               "awq_matmul: the packed weights and scales must be matrices, got %s and %s",
               ShapeUtils::shapeAsString(packed).c_str(), ShapeUtils::shapeAsString(scales).c_str());
  const LongType depth = input->sizeAt(-1);
  // A word holds eight output channels; a byte-packed column is one
  const LongType columns = words ? packed->sizeAt(1) * 8 : packed->sizeAt(1);
  const LongType groups = (depth + groupSize - 1) / groupSize;
  if (words) {
    REQUIRE_TRUE(packed->sizeAt(0) == depth, 0,
                 "awq_matmul: X has %lld channels, so the INT32 AutoAWQ words must have %lld rows (each word packs eight "
                 "output channels), but the packed weights are %s",
                 depth, depth, ShapeUtils::shapeAsString(packed).c_str());
  } else {
    const LongType codesPerByte = 8 / numBits;
    const LongType packedRows = (depth + codesPerByte - 1) / codesPerByte;
    REQUIRE_TRUE(packed->sizeAt(0) == packedRows, 0,
                 "awq_matmul: X has %lld channels, which pack %lld to a byte into %lld rows, but the packed weights "
                 "are %s",
                 depth, codesPerByte, packedRows, ShapeUtils::shapeAsString(packed).c_str());
  }
  REQUIRE_TRUE(scales->sizeAt(0) == groups && scales->sizeAt(1) == columns, 0,
               "awq_matmul: the scales must hold one value per group of %i channels and output channel, [%lld, "
               "%lld], got %s",
               groupSize, groups, columns, ShapeUtils::shapeAsString(scales).c_str());
  // Zero points: floating [groups, N] of any floating type, or, beside INT32 packed weights, AutoAWQ words [groups, N / 8]
  const bool zeroWords = zeros != nullptr && helpers::awqIsWordPacked(zeros);
  if (zeros != nullptr) {
    REQUIRE_TRUE(DataTypeUtils::isR(zeros->dataType()) || (zeroWords && words), 0,
                 "awq_matmul: zeros must be floating, or INT32 AutoAWQ words beside INT32 packed weights, got %s with "
                 "%s packed weights",
                 DataTypeUtils::asString(zeros->dataType()).c_str(),
                 DataTypeUtils::asString(packed->dataType()).c_str());
    if (zeroWords) {
      REQUIRE_TRUE(zeros->rankOf() == 2 && zeros->sizeAt(0) == groups && zeros->sizeAt(1) * 8 == columns, 0,
                   "awq_matmul: AutoAWQ zero words must be [%lld, %lld] (one word per group and eight output "
                   "channels), got %s",
                   groups, columns / 8, ShapeUtils::shapeAsString(zeros).c_str());
    } else {
      REQUIRE_TRUE(zeros->isSameShape(scales), 0, "awq_matmul: zeros must have the scales' shape %s, got %s",
                   ShapeUtils::shapeAsString(scales).c_str(), ShapeUtils::shapeAsString(zeros).c_str());
    }
  }
  REQUIRE_TRUE(bias == nullptr || bias->lengthOf() == columns, 0,
               "awq_matmul: bias must hold one value per output channel (%lld), got %lld", columns,
               bias == nullptr ? 0 : bias->lengthOf());
  std::vector<LongType> outputShape(input->shapeOf(), input->shapeOf() + input->rankOf());
  outputShape.back() = columns;
  REQUIRE_TRUE(output->isSameShape(outputShape), 0, "awq_matmul: output must be X's shape with %lld channels, got %s",
               columns, ShapeUtils::shapeAsString(output).c_str());
  if (output->isEmpty()) return Status::OK;

  // The dequantization reads floating zero points in the scales' type, so zeros of another floating type convert
  // to it first (the descriptor admits any floating zeros). AutoAWQ zero words are read as stored.
  NDArray* zeroPoints = zeros;
  if (zeros != nullptr && !zeroWords && zeros->dataType() != scales->dataType())
    zeroPoints = zeros->cast(scales->dataType());

  BUILD_SINGLE_SELECTOR(output->dataType(), awqMatmul_,
                        (block.launchContext(), input, packed, scales, zeroPoints, bias, output, groupSize, numBits),
                        SD_FLOAT_TYPES);
  if (zeroPoints != zeros) MmulHelper::deleteTemporary(zeroPoints);
  return Status::OK;
}

DECLARE_TYPES(awq_matmul) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      // floating zero points, or INT32 AutoAWQ zero words beside INT32 packed weights (the op checks which)
      ->setAllowedInputTypes(3, {ALL_FLOATS, ALL_INTS})
      ->setAllowedInputTypes(4, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS})
      ->setShapeValueInputs({})
      ->addTraits(OP_TRAIT_EXTERNAL_WORKSPACE | OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(awq_matmul) {
  auto in = inputShape->at(0);
  auto packed = inputShape->at(1);
  const int rank = shape::rank(in);
  REQUIRE_TRUE(rank >= 1, 0, "awq_matmul: X must have at least one axis");
  REQUIRE_TRUE(shape::rank(packed) == 2, 0, "awq_matmul: the packed weights must be a matrix, got rank %i",
               shape::rank(packed));
  // 4-byte integer words (INT32 AutoAWQ) pack eight output channels each; one-byte codes have one column per channel
  const DataType packedType = ArrayOptions::dataType(packed);
  const bool words = DataTypeUtils::isZ(packedType) && DataTypeUtils::sizeOf(packedType) == 4;
  std::vector<LongType> dims(shape::shapeOf(in), shape::shapeOf(in) + rank);
  dims.back() = shape::sizeAt(packed, static_cast<LongType>(1)) * (words ? 8 : 1);
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(in), 'c', dims));
}

}  // namespace ops
}  // namespace sd
#endif
