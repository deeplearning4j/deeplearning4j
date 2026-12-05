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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 21.08.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_nd)

#include <ops/declarable/headers/parity_ops.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/generic/helpers/ScatterHelper.h>

#include <string>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(scatter_nd, 3, 1, false, 0, 0) {
  // Shape-fn UB audit: indices/updates/shape used to be read unconditionally via
  // INPUT_VARIABLE(0..2). The declared NIN=3 is enforced by DeclarableOp::validateArguments on
  // the full execute() path, but a direct caller of this body is guarded explicitly here too,
  // with a clear, op-specific message instead of ShapeList/Context's generic index-not-found
  // exception.
  REQUIRE_TRUE(block.width() >= 3, 0,
               "SCATTER_ND OP: indices, updates, and shape (3 inputs) are required but only %i were provided",
               static_cast<int>(block.width()));
  auto indices = INPUT_VARIABLE(0);
  auto updates = INPUT_VARIABLE(1);
  auto shape = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  // No index rows: nothing is added, so every output element is zero (the op is FULLY_WRITING; a
  // reused output buffer must not leak its previous contents).
  // The op runs on empty inputs (EMPTY_EXECUTE); an empty z has nothing to write -- the
  // zero-length no-op every backend takes.
  // Validation (rank/shape REQUIRE_TRUE below) must run before the output is ever seeded or
  // nullified, so a rejected call leaves the caller-supplied output untouched. Nullifying first
  // (as a prior revision did) would zero the output even when the call is later rejected.
  // That holds for the host-checked path. With checkIndices over device-resident indices the
  // kernel checks them instead: the in-range rows are applied, an out-of-range one is dropped, and
  // the call fails at the next op or the plan exit (the output is then unspecified).
  if (output->isEmpty()) return Status::OK;
  if (indices->isEmpty()) {
    output->nullify();
    return Status::OK;
  }

  const bool lock = block.getBArguments()->empty() ? false : B_ARG(0);
  const bool checkIndices = block.getBArguments()->size() <= 1 ? false : B_ARG(1);

  const int indRank = indices->rankOf();
  const int updRank = updates->rankOf();
  const int shapeRank = shape->rankOf();
  const LongType shapeLen = shape->lengthOf();

  REQUIRE_TRUE(shapeRank == 1, 0, "SCATTER_ND OP: the rank of shape array must be 1, but got %i instead !", shapeRank);
  REQUIRE_TRUE(indices->sizeAt(-1) <= shapeLen, 0,
               "SCATTER_ND OP: last dimension of indices array must be <= length of shape array, but got %i and %i "
               "correspondingly !",
               indices->sizeAt(-1), shapeLen);

  REQUIRE_TRUE(
      updRank == (indRank - 1 + shapeLen - indices->sizeAt(-1)), 0,
      "SCATTER_ND OP: the equality updates_rank = (indices_rank - 1 + shape_length - last_indices_dimension) must be "
      "true for input arrays, but got instead: updates_rank = %i, shape_length = %i, last_indices_dimension = %i !",
      updRank, shapeLen, indices->sizeAt(-1));

  std::vector<LongType> outShape = shape->getBufferAsVector<LongType>();
  auto* updShapePtr = updates->getShapeAsVector();
  std::vector<LongType> updShape = *updShapePtr;
  delete updShapePtr;
  auto* indShapePtr = indices->getShapeAsVector();
  std::vector<LongType> indShape = *indShapePtr;
  delete indShapePtr;
  std::vector<LongType> expectedUpdShape(std::begin(indShape), std::end(indShape) - 1);
  std::move(std::begin(outShape) + indices->sizeAt(-1), std::end(outShape), std::back_inserter(expectedUpdShape));
  REQUIRE_TRUE(expectedUpdShape == updShape, 0,
               "SCATTER_ND OP: wrong shape of updates array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedUpdShape).c_str(), ShapeUtils::shapeAsString(updShape).c_str());

  // Host-actual indices are checked here; device-resident ones by the kernel, which records an
  // out-of-range coordinate without a sync (helpers/scatter.h).
  if (checkIndices && indices->isActualOnHostSide()) {
    const LongType numOfBadIndx = helpers::checkIndices(block.launchContext(), *indices, *output);
    REQUIRE_TRUE(numOfBadIndx == 0, 0,
                 "SCATTER_ND OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 numOfBadIndx);
  }

  if (updates->isS() || output->isS()) {
    // Strings have no addition, so they are placed instead (the R1 analogue: arithmetic refused, movement admitted):
    // every output element starts as the empty string, and entry e moves updates' e-th slice onto the output slice its
    // index tuple names. A slice named by two entries would need their sum, so that is refused by name before
    // anything is written; a tuple outside the shape is dropped, as the kernels drop it, and refused with
    // checkIndices.
    const LongType tupleLength = indices->sizeAt(-1);
    const int outRank = output->rankOf();
    LongType sliceLength = 1;
    for (int d = static_cast<int>(tupleLength); d < outRank; ++d) sliceLength *= output->sizeAt(d);
    const LongType entries = indices->lengthOf() / tupleLength;
    NDArray::preparePrimaryUse({}, {indices});
    std::vector<LongType> tuples(static_cast<size_t>(indices->lengthOf()));
    for (LongType i = 0; i < indices->lengthOf(); ++i) tuples[static_cast<size_t>(i)] = indices->e<LongType>(i);
    NDArray::registerPrimaryUse({}, {indices});
    std::vector<strings::SourceElement> map(static_cast<size_t>(output->lengthOf()));
    std::vector<LongType> namedBy(static_cast<size_t>(output->lengthOf() / sliceLength), -1);
    LongType bad = 0;
    for (LongType e = 0; e < entries; ++e) {
      LongType slice = 0;
      bool inside = true;
      for (LongType k = 0; k < tupleLength; ++k) {
        const LongType c = tuples[static_cast<size_t>(e * tupleLength + k)];
        inside = inside && c >= 0 && c < output->sizeAt(k);
        slice = slice * output->sizeAt(k) + c;
      }
      if (!inside) {
        bad++;
        continue;
      }
      if (namedBy[static_cast<size_t>(slice)] >= 0) {
        std::string tuple = "[";
        for (LongType k = 0; k < tupleLength; ++k)
          tuple += (k > 0 ? ", " : "") + std::to_string(tuples[static_cast<size_t>(e * tupleLength + k)]);
        tuple += "]";
        REQUIRE_TRUE(false, 0,
                     "SCATTER_ND OP: strings have no addition, but entries %lld and %lld both name the output slice at "
                     "index %s: each slice takes at most one string update !",
                     static_cast<long long>(namedBy[static_cast<size_t>(slice)]), static_cast<long long>(e),
                     tuple.c_str());
      }
      namedBy[static_cast<size_t>(slice)] = e;
      for (LongType k = 0; k < sliceLength; ++k) {
        map[static_cast<size_t>(slice * sliceLength + k)].source = 0;
        map[static_cast<size_t>(slice * sliceLength + k)].index = e * sliceLength + k;
      }
    }
    REQUIRE_TRUE(!checkIndices || bad == 0, 0,
                 "SCATTER_ND OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 static_cast<long long>(bad));
    strings::writeMapped("scatter_nd (strings)", std::vector<NDArray*>{updates}, *output, map);
    return Status::OK;
  }

  // initial zeroing of output
  *output = 0;

  helpers::scatterND(block.launchContext(), pairwise::Add, *indices, *updates, *output, lock, checkIndices);

  return Status::OK;
}

DECLARE_TYPES(scatter_nd) {
  // The index tuples (input 0) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement; the
  // output shape (input 2) stays SHAPE (its shape-value declaration).
  getOpDescriptor()->addInputRole(InputRole::INDEX, {0}, 3);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS})
      ->setAllowedInputTypes(1, {ALL_INTS, ALL_FLOATS, ALL_STRINGS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, ALL_STRINGS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_SCATTER_ND |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(2) (target shape) values via e<LongType>().
  getOpDescriptor()->setShapeValueInputs({2});
}

////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(scatter_nd) {
  // Shape-fn UB audit: same unconditional INPUT_VARIABLE(1)/(2) /inputShape->at(1)/(2)
  // reads as the op body above, but here it is the shape-only path itself (reachable in
  // isolation from a shape-probe caller that never goes through the execute()-only
  // validateArguments gate) -- guarded directly with a clear, op-specific message instead of
  // letting ShapeList::at()/Context::getVariable() throw their own generic index-not-found
  // exception.
  REQUIRE_TRUE(inputShape->size() >= 3, 0,
               "SCATTER_ND OP: indices, updates, and shape shapes (3 inputs) are required but only %i were "
               "provided", static_cast<int>(inputShape->size()));
  auto shape = INPUT_VARIABLE(2);
  auto updShapeInfo = inputShape->at(1);

  LongType *outShapeInfo;
  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(shape::length(inputShape->at(2))), sd::LongType);

  outShapeInfo[0] = shape::length(inputShape->at(2));
  for (int i = 0; i < outShapeInfo[0]; ++i) outShapeInfo[i + 1] = shape->e<LongType>(i);

  ShapeUtils::updateStridesAndType(outShapeInfo, updShapeInfo, shape::order(updShapeInfo));

  auto result = SHAPELIST(CONSTANT(outShapeInfo));
  RELEASE(outShapeInfo, block.getWorkspace());
  return result;
}

}  // namespace ops
}  // namespace sd

#endif
