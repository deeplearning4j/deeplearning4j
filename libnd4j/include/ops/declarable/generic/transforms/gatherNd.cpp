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
// @author Shyrma Yurii (iuriish@yahoo.com), created on 23.01.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_gather_nd)

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
// Eager gather_nd index validation (checkIndices). Called only when the indices are already
// host-visible, so it never adds a device synchronization or a D2H copy. Element k of the last
// indices dimension is a coordinate into input dimension k, so its limit is input->sizeAt(k).
// Indices may be any (offset/stepped) view.
template <typename Y>
static sd::LongType gatherNdCountBadIndices_(NDArray* indices, NDArray* input) {
  const Y* y = indices->bufferAsT<Y>();
  const sd::LongType rank = indices->rankOf();
  const sd::LongType* yShape = shape::shapeOf(indices->shapeInfo());
  const sd::LongType* yStride = shape::stride(indices->shapeInfo());
  const sd::LongType* inShape = shape::shapeOf(input->shapeInfo());

  auto func = PRAGMA_REDUCE_LONG {
    sd::LongType bad = 0;
    sd::LongType yCoords[SD_MAX_RANK];
    for (auto i = start; i < stop; i++) {
      sd::LongType yOffset;
      INDEX2COORDS(i, rank, yShape, yCoords);
      COORDS2INDEX(rank, yStride, yCoords, yOffset);
      const sd::LongType limit = inShape[yCoords[rank - 1]];
      const auto value = static_cast<sd::LongType>(y[yOffset]);
      if (value < 0 || value >= limit) bad++;
    }
    return bad;
  };
  return samediff::Threads::parallel_long(func, LAMBDA_SUML, 0, indices->lengthOf());
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(gather_nd, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // Early return if output is empty (e.g., when indices is empty)
  // Note: scalars have lengthOf() == 1, so this won't affect scalar outputs
  if (output->isEmpty()) {
    return sd::Status::OK;
  }

  // Early return if indices is empty (but not if it's a scalar)
  // Scalars have rankOf() == 0 and lengthOf() == 1
  if (indices->isEmpty()) {
    return sd::Status::OK;
  }

  const bool checkIndices = block.getBArguments()->empty() ? false : B_ARG(0);

  const int rankIn = input->rankOf();
  const int rankInd = indices->rankOf();

  REQUIRE_TRUE(
      rankInd > 0, 0,
      "GATHER_ND op: array of indexes can't be single scalar, the requirement is: rank > 0, but got rank = %i instead!",
      rankInd);
  int lastIndDim = indices->sizeAt(-1);
  REQUIRE_TRUE(lastIndDim <= rankIn, 0,
               "GATHER_ND op: the last dimension of indices array must be <= rank of input array but got %i and %i "
               "correspondingly!",
               lastIndDim, rankIn);

  // Eager validation runs only where the indices are already host-visible. Device-only indices
  // are NOT validated here - reading them would cost a stream sync + D2H copy per call. That is
  // memory-safe because the gather_nd kernels (CPU and CUDA) clamp every coordinate to
  // [0, sizeAt(k) - 1] (cross-backend gather contract).
  if (checkIndices && indices->isActualOnHostSide()) {
    sd::LongType numOfBadIndx = 0;
    BUILD_SINGLE_SELECTOR(indices->dataType(), numOfBadIndx = gatherNdCountBadIndices_, (indices, input),
                          SD_INTEGER_TYPES);
    REQUIRE_TRUE(numOfBadIndx == 0, 0,
                 "GATHER_ND OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 numOfBadIndx);
  }

  helpers::gatherND(block.launchContext(), *input, *indices, *output);

  return sd::Status::OK;
}

DECLARE_TYPES(gather_nd) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_GATHER_ND);
}

DECLARE_SHAPE_FN(gather_nd) {
  auto inShapeInfoIn = inputShape->at(0);
  auto inShapeInfoInd = inputShape->at(1);

  const int rankIn = inShapeInfoIn[0];
  const int rankInd = inShapeInfoInd[0];
  REQUIRE_TRUE(
      rankInd > 0, 0,
      "GATHER_ND op: array of indexes can't be single scalar, the requirement is: rank > 0, but got rank = %i instead!",
      rankInd);
  const int lastIndDim = inShapeInfoInd[rankInd];
  REQUIRE_TRUE(lastIndDim <= rankIn, 0,
               "GATHER_ND op: the last dimension of indices array must be <= rank of input array but got %i and %i "
               "correspondingly!",
               lastIndDim, rankIn);

  int outRank = (rankInd - 1) + (rankIn - lastIndDim);

  sd::LongType* outShapeInfo = nullptr;
  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);

  outShapeInfo[0] = outRank;

  for (int i = 1; i <= rankInd - 1; ++i) outShapeInfo[i] = inShapeInfoInd[i];

  for (int i = 0; i < rankIn - lastIndDim; ++i) outShapeInfo[rankInd + i] = inShapeInfoIn[lastIndDim + i + 1];

  ShapeUtils::updateStridesAndType(outShapeInfo, inShapeInfoIn, 'c');
  // ArrayOptions::setDataType(outShapeInfo, ArrayOptions::dataType(inShapeInfoIn));
  return SHAPELIST(CONSTANT(outShapeInfo));
}

}  // namespace ops
}  // namespace sd

#endif
