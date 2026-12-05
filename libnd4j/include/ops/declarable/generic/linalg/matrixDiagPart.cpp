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
// Created to use with batched tensor by GS <sgazeos@gmail.com> 3/21/2018
//

#include <helpers/StringMovement.h>
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/matrix_diag_part.h>

#if NOT_EXCLUDED(OP_matrix_diag_part)

namespace sd {
namespace ops {
CUSTOM_OP_IMPL(matrix_diag_part, 1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  const int inRank = input->rankOf();

  REQUIRE_TRUE(inRank >= 2, 0, "CUSTOM_OP matrix_diag_part: input array must have rank >= 2, but %i given!", inRank);

  if (input->isS()) {
    REQUIRE_TRUE(output->isS(), 0, "CUSTOM_OP matrix_diag_part: string input requires string output, got %s!",
                 DataTypeUtils::asString(output->dataType()).c_str());
    const int outRank = output->rankOf();
    REQUIRE_TRUE(outRank == inRank - 1, 0,
                 "CUSTOM_OP matrix_diag_part: output rank must equal input rank - 1, got %i for input rank %i!",
                 outRank, inRank);
    for (int d = 0; d < outRank - 1; ++d) {
      REQUIRE_TRUE(output->sizeAt(d) == input->sizeAt(d), 0,
                   "CUSTOM_OP matrix_diag_part: batch dimension %i mismatch (%lld vs %lld)!", d,
                   static_cast<long long>(output->sizeAt(d)), static_cast<long long>(input->sizeAt(d)));
    }
    const LongType lastDimension = sd::math::sd_min(input->sizeAt(-2), input->sizeAt(-1));
    REQUIRE_TRUE(output->sizeAt(-1) == lastDimension, 0,
                 "CUSTOM_OP matrix_diag_part: output diagonal length must be %lld, got %lld!",
                 static_cast<long long>(lastDimension), static_cast<long long>(output->sizeAt(-1)));
    const LongType outLen = output->lengthOf();
    if (outLen == 0) return Status::OK;
    const LongType* inShape = shape::shapeOf(input->shapeInfo());
    const LongType* outShape = shape::shapeOf(output->shapeInfo());
    std::vector<LongType> map(static_cast<size_t>(outLen));
    LongType outCoords[SD_MAX_RANK];
    LongType inCoords[SD_MAX_RANK];
    for (LongType outIdx = 0; outIdx < outLen; ++outIdx) {
      strings::cCoordsOf(outIdx, outRank, outShape, outCoords);
      for (int d = 0; d < outRank - 1; ++d) inCoords[d] = outCoords[d];
      const LongType diagIdx = outCoords[outRank - 1];
      inCoords[inRank - 2] = diagIdx;
      inCoords[inRank - 1] = diagIdx;
      map[static_cast<size_t>(outIdx)] = strings::cIndexOf(inRank, inShape, inCoords);
    }
    strings::writeMapped("matrix_diag_part", *input, *output, map);
    return Status::OK;
  }

  output->nullify();
  return helpers::matrixDiagPart(block.launchContext(), input, output);
}

DECLARE_SHAPE_FN(matrix_diag_part) {
  LongType * outShapeInfo = nullptr;
  auto in = inputShape->at(0);
  LongType inRank = shape::rank(in);

  REQUIRE_TRUE(inRank >= 2, 0, "CUSTOM_OP matrix_diag_part: input array must have rank >= 2, but %i given!", inRank);

  LongType outRank = inRank - 1;
  LongType lastDimension = sd::math::sd_min(shape::sizeAt(in, static_cast<LongType>(-1)), shape::sizeAt(in, static_cast<LongType>(-2)));
  if (outRank == 1) {
    // output shape is a vector with size min(sizeAt(0), sizeAt(1))
    outShapeInfo = ConstantShapeHelper::getInstance().vectorShapeInfo(lastDimension, ArrayOptions::dataType(in));
  } else {
    LongType* anShapeInfo;
    ALLOCATE(anShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);
    anShapeInfo[0] = outRank;
    for (LongType i = 0; i < outRank - 1; ++i) anShapeInfo[i + 1] = shape::sizeAt(in, i);
    anShapeInfo[outRank] = lastDimension;

    ShapeUtils::updateStridesAndType(anShapeInfo, in, shape::order(in));
    outShapeInfo = CONSTANT(anShapeInfo);
    RELEASE(anShapeInfo, block.getWorkspace());
  }
  return SHAPELIST(outShapeInfo);
}

DECLARE_TYPES(matrix_diag_part) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // FP8 (ADR-0166): gathers elements without reading their values: a bit-exact UINT8 byte copy.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd
#endif
