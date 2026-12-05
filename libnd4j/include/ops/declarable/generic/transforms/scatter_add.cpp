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
// @author raver119@gmail.com, created on 24.11.17.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_add)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/generic/helpers/ScatterHelper.h>

namespace sd {
namespace ops {

OP_IMPL(scatter_add, 3, 1, true) {
    auto input = INPUT_VARIABLE(0);
    auto indices = INPUT_VARIABLE(1);
    auto updates = INPUT_VARIABLE(2);
    auto output = OUTPUT_VARIABLE(0);

    // z is the input plus the scattered rows; with no index rows it is the input alone.
    // z is seeded only after the shapes and (with checkIndices) host-actual indices have been
    // validated, so a call rejected there leaves z untouched -- the scatter_nd contract. With
    // device-resident indices the kernel checks them instead: the in-range rows are applied, an
    // out-of-range one is dropped, and the call fails at the next op or the plan exit (z is then
    // unspecified).
    // The op runs on empty inputs (EMPTY_EXECUTE); an empty z has nothing to write -- the
    // zero-length no-op every backend takes.
    if (output->isEmpty()) return Status::OK;
    if(indices->isEmpty()) {
      if (!block.isInplace()) output->assign(input);
      return Status::OK;
    }

    const bool lock = block.getBArguments()->empty() ? false : B_ARG(0);
    const bool checkIndices = block.getBArguments()->size() <= 1 ? false : B_ARG(1);

    const int inRank  = input->rankOf();
    const int indRank = indices->rankOf();
    const int updRank = updates->rankOf();
    const LongType indLen = indices->lengthOf();

    REQUIRE_TRUE(inRank > 0, 0, "SCATTER_ADD OP: input should not be scalar !");

    if(inRank == 1) {
        REQUIRE_TRUE(indices->isSameShape(updates), 0, "SCATTER_ADD OP: when input array has rank = 1 then indices and updates must have the same shapes, but got %s and %s correspondingly !", ShapeUtils::shapeAsString(indices).c_str(), ShapeUtils::shapeAsString(updates).c_str());
    }
    else if (inRank == updRank && indices->isVector()) {
        auto* updShapeVec = updates->getShapeAsVector();
        auto* inShapeVec  = input->getShapeAsVector();
        std::vector<LongType> expectedUpdShape = {indices->lengthOf()};
        expectedUpdShape.insert(expectedUpdShape.end(), inShapeVec->begin()+1, inShapeVec->end());
        const bool updShapeMatches = expectedUpdShape == *updShapeVec;
        const std::string updShapeText = ShapeUtils::shapeAsString(*updShapeVec);
        delete updShapeVec;
        delete inShapeVec;
        REQUIRE_TRUE(updShapeMatches, 0, "SCATTER_ADD OP: wrong shape of updates array, expected is %s, but got %s instead !", ShapeUtils::shapeAsString(expectedUpdShape).c_str(), updShapeText.c_str());

    }
    else {

        REQUIRE_TRUE(updRank == indRank + inRank - 1, 0, "SCATTER_ADD OP: wrong rank of updates array, expected is %i, but got %i instead !", indRank + inRank - 1 , updRank);

        auto* updShapeVec = updates->getShapeAsVector();
        auto* inShapeVec  = input->getShapeAsVector();
        auto* indShapeVec = indices->getShapeAsVector();
        std::vector<LongType> expectedUpdShape = *indShapeVec;
        expectedUpdShape.insert(expectedUpdShape.end(), inShapeVec->begin() + LongType(1L), inShapeVec->end());
        const bool updShapeMatches = expectedUpdShape == *updShapeVec;
        const std::string updShapeText = ShapeUtils::shapeAsString(*updShapeVec);
        delete updShapeVec;
        delete inShapeVec;
        delete indShapeVec;
        REQUIRE_TRUE(updShapeMatches, 0, "SCATTER_ADD OP: wrong shape of updates array, expected is %s, but got %s instead !", ShapeUtils::shapeAsString(expectedUpdShape).c_str(), updShapeText.c_str());

    }

    if (!indices->isEmpty()) {

        // Host-actual indices are checked here; device-resident ones by the kernel, which records an
        // out-of-range index without a sync (helpers/scatter.h).
        if (checkIndices && indices->isActualOnHostSide()) {
            const LongType numOfBadIndx = helpers::checkIndices(block.launchContext(), *indices, *output, 0);
            REQUIRE_TRUE(numOfBadIndx == 0, 0, "SCATTER_ADD OP: please check elements of indices-array, total number of wrong elements is %lld!", numOfBadIndx);
        }

        if (!block.isInplace()) output->assign(input);
        helpers::scatter(block.launchContext(), pairwise::Add, *indices, *updates, *output, lock, checkIndices);
    }

    return Status::OK;
}

DECLARE_SYN(ScatterAdd, scatter_add);

DECLARE_TYPES(scatter_add) {
  // The indices (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
    getOpDescriptor()
        ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS})
        ->setAllowedInputTypes(1, {ALL_INTS})
        ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS})
        ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT);
}

}
}

#endif
