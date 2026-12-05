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
// marlin_matmul - matmul with row-major nibble-packed INT4 weights
//
// Z = X @ W for a weight W [K, N] stored as one unsigned 4-bit code per element, row-major along (k, n):
// the byte at flat (k * N + n) / 2 of the packed weights [K, N / 2] holds the code of element (k, n) in
// its low nibble when k * N + n is even and its high nibble when odd (N even). Each group of groupSize
// input channels dequantizes by its per-output-channel scale, the zero point being the middle of the
// code range, 8:
//   W[k, n] = (code(k, n) - 8) * scales[k / groupSize, n]
// groupSize <= 0 means one per-channel group. The scales hold the input's data type. On CUDA the GEMM
// accumulates in FP32 (CUBLAS_COMPUTE_32F, marlinGemm's GemmEx call); the CPU reference computes in
// FLOAT32. This is the marlinGemm helper's implemented contract (helpers/weight_dequant.h); the Marlin
// kernel's own pre-permuted tile format is a different layout, served by ADR-0123's tensor-core mainloop
// instead of this op.

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_marlin_matmul)
#include <helpers/ShapeUtils.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/weight_dequant.h>
#include <ops/op_types.h>

#include <vector>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(marlin_matmul, 3, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto packed = INPUT_VARIABLE(1);
  auto scales = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  const int groupSize = static_cast<int>(INT_ARG_OR(0, -1));

  REQUIRE_TRUE(groupSize > 0 || groupSize == -1, 0,
               "marlin_matmul: groupSize must be positive or -1 for one per-channel group, got %i", groupSize);
  REQUIRE_TRUE(input->rankOf() == 2, 0,
               "marlin_matmul: X must be a [M, K] matrix, got rank %i", input->rankOf());
  REQUIRE_TRUE(packed->rankOf() == 2 && scales->rankOf() == 2, 0,
               "marlin_matmul: the packed weights and scales must be matrices, got %s and %s",
               ShapeUtils::shapeAsString(packed).c_str(), ShapeUtils::shapeAsString(scales).c_str());
  // One-byte integer codes: the helpers read uint8_t nibbles
  REQUIRE_TRUE(DataTypeUtils::isZ(packed->dataType()) && packed->sizeOfT() == 1, 0,
               "marlin_matmul: the packed weights must hold one-byte integer codes, got %s",
               DataTypeUtils::asString(packed->dataType()).c_str());
  REQUIRE_TRUE(scales->dataType() == input->dataType(), 0,
               "marlin_matmul: the scales must have the input's data type %s, got %s",
               DataTypeUtils::asString(input->dataType()).c_str(),
               DataTypeUtils::asString(scales->dataType()).c_str());
  const LongType M = input->sizeAt(0);
  const LongType K = input->sizeAt(1);
  const LongType columns = packed->sizeAt(1) * 2;
  const LongType numGroups = groupSize > 0 ? (K + groupSize - 1) / groupSize : 1;
  // Byte row k pairs elements (k, 2c) and (k, 2c + 1) along n: N must be even
  REQUIRE_TRUE(columns % 2 == 0, 0,
               "marlin_matmul: the packed weights pair two output channels per byte, so N = %lld must be even",
               columns);
  REQUIRE_TRUE(packed->sizeAt(0) == K, 0,
               "marlin_matmul: X has %lld input channels, so the packed weights must have %lld rows "
               "(one code per element), but they are %s", K, K, ShapeUtils::shapeAsString(packed).c_str());
  REQUIRE_TRUE(scales->sizeAt(0) == numGroups && scales->sizeAt(1) == columns, 0,
               "marlin_matmul: the scales must hold one value per group of %i channels and output channel, "
               "[%lld, %lld], got %s", groupSize, numGroups, columns, ShapeUtils::shapeAsString(scales).c_str());
  const std::vector<LongType> outputShape = {M, columns};
  REQUIRE_TRUE(output->isSameShape(outputShape) && output->dataType() == input->dataType(), 0,
               "marlin_matmul: output must be [%lld, %lld] of the input's data type, got %s",
               M, columns, ShapeUtils::shapeAsString(output).c_str());
  if (output->isEmpty()) return Status::OK;

  // The helpers index every operand through raw flat buffers (ld K / ld N); materialize dense
  // row-major temporaries when given F-ordered or strided views and copy back into output.
  NDArray* inputC = !shape::isDenseRowMajor(input->shapeInfo()) ? input->dup('c') : nullptr;
  NDArray* packedC = !shape::isDenseRowMajor(packed->shapeInfo()) ? packed->dup('c') : nullptr;
  NDArray* scalesC = !shape::isDenseRowMajor(scales->shapeInfo()) ? scales->dup('c') : nullptr;
  NDArray* outC = nullptr;
  if (!shape::isDenseRowMajor(output->shapeInfo())) {
    std::vector<LongType> outDims = outputShape;
    outC = new NDArray('c', outDims, output->dataType(), block.launchContext());
  }

  helpers::marlinGemm(block.launchContext(), inputC ? inputC : input, packedC ? packedC : packed,
                      scalesC ? scalesC : scales, outC ? outC : output, nullptr, groupSize);
  if (outC != nullptr) {
    output->assign(outC);
    delete outC;
  }
  delete inputC;
  delete packedC;
  delete scalesC;
  return Status::OK;
}

DECLARE_TYPES(marlin_matmul) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {DataType::FLOAT32, DataType::HALF})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {DataType::FLOAT32, DataType::HALF})
      ->setAllowedOutputTypes({DataType::FLOAT32, DataType::HALF})
      ->setShapeValueInputs({})
      ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(marlin_matmul) {
  auto in = inputShape->at(0);
  auto packed = inputShape->at(1);
  REQUIRE_TRUE(shape::rank(in) == 2, 0, "marlin_matmul: X must be a [M, K] matrix, got rank %i", shape::rank(in));
  REQUIRE_TRUE(shape::rank(packed) == 2, 0, "marlin_matmul: the packed weights must be a matrix, got rank %i",
               shape::rank(packed));
  // One code per element, two per byte: the output's last axis is the packed weights' second axis times 2
  std::vector<LongType> dims = {shape::sizeAt(in, 0), shape::sizeAt(packed, 1) * 2};
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(in), 'c', dims));
}

}  // namespace ops
}  // namespace sd
#endif
