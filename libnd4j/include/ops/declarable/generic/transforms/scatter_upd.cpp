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
// Created by raver119 on 24.11.17.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_upd)

#include <ops/declarable/headers/parity_ops.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/generic/helpers/ScatterHelper.h>

namespace sd {
namespace ops {
OP_IMPL(scatter_upd, 3, 1, true) {
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto updates = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);

  // z is the input with the scattered rows written; with no index rows it is the input alone.
  // z is seeded only after the shapes and (with checkIndices) host-actual indices have been
  // validated, so a call rejected there leaves z untouched -- the scatter_nd contract. With
  // device-resident indices the kernel checks them instead: the in-range rows are written, an
  // out-of-range one is dropped, and the call fails at the next op or the plan exit (z is then
  // unspecified).
  // The op runs on empty inputs (EMPTY_EXECUTE); an empty z has nothing to write -- the
  // zero-length no-op every backend takes.
  if (output->isEmpty()) return Status::OK;
  if(indices->isEmpty()) {
    if (!block.isInplace()) output->assign(input);
    return Status::OK;
  }

  const bool lock = block.getBArguments()->empty() ? true : B_ARG(0);
  const bool checkIndices = block.getBArguments()->size() <= 1 ? false : B_ARG(1);

  const int inRank = input->rankOf();
  const int indRank = indices->rankOf();
  const int updRank = updates->rankOf();

  REQUIRE_TRUE(inRank > 0, 0, "SCATTER_UPD OP: input should not be scalar !");

  if (inRank == 1) {
    REQUIRE_TRUE(indices->isSameShape(updates), 0,
                 "SCATTER_UPD OP: when input array has rank = 1 then indices and updates must have the same shapes, "
                 "but got %s and %s correspondingly !",
                 ShapeUtils::shapeAsString(indices).c_str(), ShapeUtils::shapeAsString(updates).c_str());
  } else if (inRank == updRank && indices->isVector()) {
    auto* updShapeVec = updates->getShapeAsVector();
    auto* inShapeVec = input->getShapeAsVector();
    std::vector<LongType> expectedUpdShape = {indices->lengthOf()};
    expectedUpdShape.insert(expectedUpdShape.end(), inShapeVec->begin() + 1, inShapeVec->end());

    REQUIRE_TRUE(expectedUpdShape == *updShapeVec, 0,
                 "SCATTER_UPD OP: wrong shape of updates array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expectedUpdShape).c_str(), ShapeUtils::shapeAsString(*updShapeVec).c_str());
    delete updShapeVec;
    delete inShapeVec;
  } else {
    REQUIRE_TRUE(updRank == indRank + inRank - 1, 0,
                 "SCATTER_UPD OP: wrong rank of updates array, expected is %i, but got %i instead !",
                 indRank + inRank - 1, updRank);

    auto* updShapeVec = updates->getShapeAsVector();
    auto* inShapeVec = input->getShapeAsVector();
    auto* indShapeVec = indices->getShapeAsVector();
    std::vector<LongType> expectedUpdShape = *indShapeVec;
    expectedUpdShape.insert(expectedUpdShape.end(), inShapeVec->begin() + 1, inShapeVec->end());

    REQUIRE_TRUE(expectedUpdShape == *updShapeVec, 0,
                 "SCATTER_UPD OP: wrong shape of updates array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expectedUpdShape).c_str(), ShapeUtils::shapeAsString(*updShapeVec).c_str());
    delete updShapeVec;
    delete inShapeVec;
    delete indShapeVec;
  }

  if (input->isS() || updates->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h): z starts as the input (source 0); entry e (the
    // indices' C order) then moves updates' e-th slice (source 1) onto the input's dim-0 slice indices[e], serially
    // in entry order, so the last entry naming a slice wins (the lock=true result for numbers). An index outside dim
    // 0 leaves its slice as the input's, as the kernels drop it, and is refused with checkIndices before any write.
    REQUIRE_TRUE(output->isSameShape(input), 0, "SCATTER_UPD OP: the output %s must have the input's shape %s !",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(input).c_str());
    const LongType count = output->lengthOf();
    const LongType rows = input->sizeAt(0);
    const LongType sliceLength = count / rows;
    NDArray::preparePrimaryUse({}, {indices});
    std::vector<LongType> picks(static_cast<size_t>(indices->lengthOf()));
    for (LongType e = 0; e < indices->lengthOf(); ++e) picks[static_cast<size_t>(e)] = indices->e<LongType>(e);
    NDArray::registerPrimaryUse({}, {indices});
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    for (LongType o = 0; o < count; ++o) {
      map[static_cast<size_t>(o)].source = 0;
      map[static_cast<size_t>(o)].index = o;
    }
    LongType bad = 0;
    for (LongType e = 0; e < static_cast<LongType>(picks.size()); ++e) {
      const LongType row = picks[static_cast<size_t>(e)];
      if (row < 0 || row >= rows) {
        bad++;
        continue;
      }
      for (LongType k = 0; k < sliceLength; ++k) {
        map[static_cast<size_t>(row * sliceLength + k)].source = 1;
        map[static_cast<size_t>(row * sliceLength + k)].index = e * sliceLength + k;
      }
    }
    REQUIRE_TRUE(!checkIndices || bad == 0, 0,
                 "SCATTER_UPD OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 static_cast<long long>(bad));
    strings::writeMapped("scatter_upd (strings)", std::vector<NDArray*>{input, updates}, *output, map);
    return Status::OK;
  }

  if (!indices->isEmpty()) {
    // Host-actual indices are checked here; device-resident ones by the kernel, which records an
    // out-of-range index without a sync (helpers/scatter.h).
    if (checkIndices && indices->isActualOnHostSide()) {
      const LongType numOfBadIndx = helpers::checkIndices(block.launchContext(), *indices, *output, 0);
      REQUIRE_TRUE(numOfBadIndx == 0, 0,
                   "SCATTER_UPD OP: please check elements of indices-array, total number of wrong elements is %lld!",
                   numOfBadIndx);
    }

    if (!block.isInplace()) output->assign(input);
    helpers::scatter(block.launchContext(), pairwise::CopyPws, *indices, *updates, *output, lock, checkIndices);
  }

  return Status::OK;
}
DECLARE_SYN(ScatterUpdate, scatter_upd);

DECLARE_TYPES(scatter_upd) {
  // The indices (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, ALL_STRINGS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS, ALL_STRINGS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, ALL_STRINGS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
}
}  // namespace ops
}  // namespace sd

#endif
