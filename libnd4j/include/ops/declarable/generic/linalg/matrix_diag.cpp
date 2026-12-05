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
// @author GS <sgazeos@gmail.com> 3/21/2018
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/matrixSetDiag.h>

#if NOT_EXCLUDED(OP_matrix_diag)
namespace sd {
namespace ops {

CUSTOM_OP_IMPL(matrix_diag, 1, 1, false, 0, 0) {
  auto diagonal = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(!diagonal->isScalar(), 0,
               "CUSTOM_OP matrix_diag: input diagonal array must be at list a vector, but scalar was given!");

  helpers::matrixSetDiag(block.launchContext(), *output, *diagonal, *output, true);

  return Status::OK;
}

DECLARE_SHAPE_FN(matrix_diag) {
  LongType* outShapeInfo = nullptr;
  auto in = inputShape->at(0);
  int inRank = shape::rank(in);

  //  if for example diagonal array has shape [A,B,C] then output array has shape [A,B,C,C]

  int outRank = inRank + 1;

  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);
  outShapeInfo[0] = outRank;
  for (LongType i = 0; i < inRank; ++i) outShapeInfo[i + 1] = shape::sizeAt(in, i);
  outShapeInfo[outRank] = shape::sizeAt(in, static_cast<LongType>(-1));

  ShapeUtils::updateStridesAndType(outShapeInfo, in, shape::order(in));

  auto outputShapeInfo = CONSTANT(outShapeInfo);
  RELEASE(outShapeInfo, block.getWorkspace());
  return SHAPELIST(outputShapeInfo);
}

DECLARE_TYPES(matrix_diag) {
  // ADR-0203 section 2: every output element is a copy of one input element or the +0 fill.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // FP8 (ADR-0166): places elements without reading their values: a bit-exact UINT8 byte copy (off-diagonal +0).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::STORAGE_COPY);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
