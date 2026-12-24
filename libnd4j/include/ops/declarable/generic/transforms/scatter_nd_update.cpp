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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 24.08.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_scatter_nd_update)

#include <ops/declarable/headers/parity_ops.h>
#include <graph/DspDeviceDispatch.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/generic/helpers/ScatterHelper.h>
#include <cstring>

namespace sd {
namespace ops {

OP_IMPL(scatter_nd_update, 3, 1, true) {
  // Shape-fn UB audit: input/indices/updates used to be read unconditionally via
  // INPUT_VARIABLE(0..2). The declared NIN=3 is enforced by DeclarableOp::validateArguments on
  // the full execute() path, but a direct caller of this body is guarded explicitly here too,
  // with a clear, op-specific message instead of Context's generic index-not-found exception.
  REQUIRE_TRUE(block.width() >= 3, 0,
               "SCATTER_ND_UPDATE OP: input, indices, and updates (3 inputs) are required but only %i were "
               "provided", static_cast<int>(block.width()));
  auto input = INPUT_VARIABLE(0);
  auto indices = INPUT_VARIABLE(1);
  auto updates = INPUT_VARIABLE(2);
  auto output = OUTPUT_VARIABLE(0);
  // No index rows: nothing is updated, so the result is the input itself.
  // The op runs on empty inputs (EMPTY_EXECUTE); an empty z has nothing to write -- the
  // zero-length no-op every backend takes.
  if (output->isEmpty()) return Status::OK;
  if (indices->isEmpty()) {
    if (!block.isInplace()) output->assign(input);
    return Status::OK;
  }

  const bool lock = block.getBArguments()->empty() ? true : B_ARG(0);
  const bool checkIndices = block.getBArguments()->size() <= 1 ? false : B_ARG(1);

  const int inRank = input->rankOf();
  const int indRank = indices->rankOf();
  const int updRank = updates->rankOf();

  const LongType indLastDim = indices->sizeAt(-1);

  REQUIRE_TRUE(
      indLastDim <= inRank, 0,
      "SCATTER_ND_UPDATE OP: the last dimension of indices array must be <= input_array_rank, but got %i instead !",
      indLastDim);
  REQUIRE_TRUE(
      updRank == (indRank - 1 + inRank - indLastDim), 0,
      "SCATTER_ND_UPDATE OP: the equality updates_rank = (indices_rank - 1 + input_rank - last_indices_dimension) must "
      "be true for input arrays, but got instead: updates_rank = %i, indices_rank = %i, last_indices_dimension = %i !",
      updRank, indRank, indLastDim);

  const LongType* inDims = shape::shapeOf(input->shapeInfo());
  const LongType* updDims = shape::shapeOf(updates->shapeInfo());
  const LongType* indDims = shape::shapeOf(indices->shapeInfo());
  bool updShapeOk = true;
  for (int d = 0; d < indRank - 1; ++d) {
    if (updDims[d] != indDims[d]) {
      updShapeOk = false;
      break;
    }
  }
  if (updShapeOk) {
    const int tailOffset = indRank - 1;
    for (int d = static_cast<int>(indLastDim); d < inRank; ++d) {
      if (updDims[tailOffset + (d - static_cast<int>(indLastDim))] != inDims[d]) {
        updShapeOk = false;
        break;
      }
    }
  }
  if (!updShapeOk) {
    std::vector<LongType> expectedUpdShape;
    expectedUpdShape.reserve(static_cast<size_t>(updRank));
    for (int d = 0; d < indRank - 1; ++d) expectedUpdShape.push_back(indDims[d]);
    for (int d = static_cast<int>(indLastDim); d < inRank; ++d) expectedUpdShape.push_back(inDims[d]);
    std::vector<LongType> updShape(updDims, updDims + updRank);
    REQUIRE_TRUE(false, 0,
                 "SCATTER_ND_UPDATE OP: wrong shape of updates array, expected is %s, but got %s instead !",
                 ShapeUtils::shapeAsString(expectedUpdShape).c_str(), ShapeUtils::shapeAsString(updShape).c_str());
  }

  // Host-actual indices are checked here; device-resident ones by the kernel, which records an
  // out-of-range coordinate without a sync (helpers/scatter.h).
  if (checkIndices && indices->isActualOnHostSide()) {
    const LongType numOfBadIndx = helpers::checkIndices(block.launchContext(), *indices, *output);
    REQUIRE_TRUE(
        numOfBadIndx == 0, 0,
        "SCATTER_ND_UPDATE OP: please check elements of indices-array, total number of wrong elements is %lld!",
        numOfBadIndx);
  }

  if (input->isS() || updates->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h): z starts as the input (source 0); entry e then moves
    // updates' e-th slice (source 1) onto the input slice its index tuple names, serially in entry order, so the last
    // entry naming a slice wins (the lock=true result for numbers). A tuple outside the input leaves its slice as the
    // input's, as the kernels drop it, and is refused with checkIndices before any write.
    REQUIRE_TRUE(output->isSameShape(input), 0,
                 "SCATTER_ND_UPDATE OP: the output %s must have the input's shape %s !",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(input).c_str());
    const LongType count = output->lengthOf();
    LongType sliceLength = 1;
    for (LongType d = indLastDim; d < inRank; ++d) sliceLength *= inDims[d];
    const LongType entries = indices->lengthOf() / indLastDim;
    NDArray::preparePrimaryUse({}, {indices});
    std::vector<LongType> tuples(static_cast<size_t>(indices->lengthOf()));
    for (LongType i = 0; i < indices->lengthOf(); ++i) tuples[static_cast<size_t>(i)] = indices->e<LongType>(i);
    NDArray::registerPrimaryUse({}, {indices});
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    for (LongType o = 0; o < count; ++o) {
      map[static_cast<size_t>(o)].source = 0;
      map[static_cast<size_t>(o)].index = o;
    }
    LongType bad = 0;
    for (LongType e = 0; e < entries; ++e) {
      LongType slice = 0;
      bool inside = true;
      for (LongType k = 0; k < indLastDim; ++k) {
        const LongType c = tuples[static_cast<size_t>(e * indLastDim + k)];
        inside = inside && c >= 0 && c < inDims[k];
        slice = slice * inDims[k] + c;
      }
      if (!inside) {
        bad++;
        continue;
      }
      for (LongType k = 0; k < sliceLength; ++k) {
        map[static_cast<size_t>(slice * sliceLength + k)].source = 1;
        map[static_cast<size_t>(slice * sliceLength + k)].index = e * sliceLength + k;
      }
    }
    REQUIRE_TRUE(!checkIndices || bad == 0, 0,
                 "SCATTER_ND_UPDATE OP: please check elements of indices-array, total number of wrong elements is %lld!",
                 static_cast<long long>(bad));
    strings::writeMapped("scatter_nd_update (strings)", std::vector<NDArray*>{input, updates}, *output, map);
    return Status::OK;
  }

  if (!block.isInplace()) {
    const bool fastCpuDenseCopy =
        !sd::graph::dspHasDeviceMemory() && input->dataType() == output->dataType() &&
        input->lengthOf() == output->lengthOf() && input->isSameShape(output) &&
        !input->hasPaddedBuffer() && !output->hasPaddedBuffer() &&
        shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo());
    if (fastCpuDenseCopy) {
      if (input->buffer() != output->buffer()) {
        NDArray::preparePrimaryUse({output}, {input});
        std::memcpy(output->buffer(), input->buffer(),
                    static_cast<size_t>(input->lengthOf()) * DataTypeUtils::sizeOf(input->dataType()));
        NDArray::registerPrimaryUse({output}, {input});
      }
    } else {
      output->assign(input);
    }
  }

  helpers::scatterND(block.launchContext(), pairwise::CopyPws, *indices, *updates, *output, lock, checkIndices);

  return Status::OK;
}

DECLARE_TYPES(scatter_nd_update) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // The index tuples (input 1) are an INDEX input (ADR-0166 "Input roles"), mirrored by the row's IndexMovement.
  getOpDescriptor()->addInputRole(InputRole::INDEX, {1}, 3);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, ALL_STRINGS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS, ALL_FLOATS, ALL_STRINGS})
      ->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, ALL_STRINGS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_SCATTER_ND_UPDATE | OP_TRAIT_FULLY_WRITING);
}

}  // namespace ops
}  // namespace sd

#endif
