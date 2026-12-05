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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 07.06.2018
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mirror_pad)

#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(mirror_pad, 2, 1, false, 0, 1) {
  // Shape-fn UB audit: paddings (input 1) and the mode IArg used to be read
  // unconditionally. Guarded explicitly here (not just relying on the execute()-only
  // validateArguments/validateNonEmptyInput gate) so the contract holds even on a path that
  // calls this op body directly without going through that gate first.
  REQUIRE_TRUE(block.width() > 1, 0, "MIRROR_PAD op: paddings (input 1) is required but was not provided");
  REQUIRE_TRUE(block.numI() > 0, 0, "MIRROR_PAD op: mode is required as IArg(0) but was not provided");
  auto input = INPUT_VARIABLE(0);
  auto paddings = INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);

  const int mode = INT_ARG(0);  // 0 - REFLECT, else - SYMMETRIC
  const int includeBorder = mode ? 0 : 1;
  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h), mirrored as helpers::mirrorPad mirrors numbers:
    // mode 0 (REFLECT) leaves the edge out, any other mode (SYMMETRIC) repeats it; a rank-0 input fills every
    // element, and rank-1 paddings pad every dimension alike. A padding past one reflection would read outside the
    // input, so it is refused (REFLECT: at most extent - 1 per side, SYMMETRIC: at most extent).
    const int rank = input->rankOf();
    const sd::LongType count = output->lengthOf();
    std::vector<sd::LongType> map(static_cast<size_t>(count), 0);
    if (rank > 0) {
      REQUIRE_TRUE(output->rankOf() == rank, 0, "MIRROR_PAD op: a rank-%i input pads into a rank-%i output, got %i",
                   rank, rank, output->rankOf());
      const sd::LongType border = mode ? 1 : 0;
      const bool paddingsIsRank1 = paddings->rankOf() == 1;
      std::vector<sd::LongType> before(static_cast<size_t>(rank));
      NDArray::preparePrimaryUse({}, {paddings});
      for (int d = 0; d < rank; ++d)
        before[d] = paddingsIsRank1 ? paddings->e<sd::LongType>(0) : paddings->e<sd::LongType>(d, 0);
      NDArray::registerPrimaryUse({}, {paddings});
      const sd::LongType* extents = shape::shapeOf(input->shapeInfo());
      const sd::LongType* outExtents = shape::shapeOf(output->shapeInfo());
      for (int d = 0; d < rank; ++d) {
        const sd::LongType after = outExtents[d] - before[d] - extents[d];
        const sd::LongType most = extents[d] - 1 + border;
        REQUIRE_TRUE(before[d] >= 0 && after >= 0 && before[d] <= most && after <= most, 0,
                     "MIRROR_PAD op: dimension %i of extent %lld pads %lld before and %lld after, but %s mode mirrors "
                     "at most %lld per side !",
                     d, static_cast<long long>(extents[d]), static_cast<long long>(before[d]),
                     static_cast<long long>(after), mode ? "SYMMETRIC" : "REFLECT", static_cast<long long>(most));
      }
      sd::LongType coords[SD_MAX_RANK];
      for (sd::LongType o = 0; o < count; ++o) {
        strings::cCoordsOf(o, rank, outExtents, coords);
        for (int d = 0; d < rank; ++d) {
          sd::LongType v = coords[d] - before[d];
          if (v < 0)
            v = -v - border;
          else if (v >= extents[d])
            v = 2 * (extents[d] - 1) + border - v;
          coords[d] = v;
        }
        map[static_cast<size_t>(o)] = strings::cIndexOf(rank, extents, coords);
      }
    }
    if (count > 0) strings::writeMapped("mirror_pad (strings)", *input, *output, map);
    return sd::Status::OK;
  }
  helpers::mirrorPad(block.launchContext(), *input, *paddings, *output, mode);

  return sd::Status::OK;
}

DECLARE_TYPES(mirror_pad) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // A pure gather of input elements: helpers::mirrorPad dispatches over SD_COMMON_TYPES on CPU and CUDA,
  // and TF's MirrorPad takes every numeric and bool type
  // Strings mirror through strings::writeMapped (op body).
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS});
  getOpDescriptor()->setAllowedInputTypes(1, {DataType::INT32, DataType::INT64});  // to conform with TF
  getOpDescriptor()->setAllowedOutputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL, ALL_STRINGS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn always reads paddings from INPUT_VARIABLE(1) via e<LongType>().
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(mirror_pad) {
  // Shape-fn UB audit: this shape fn is reachable from a shape-only probe path that
  // does not go through DeclarableOp::validateArguments/validateNonEmptyInput (those gate only
  // the full execute() path), so the second input and the mode IArg it reads below are guarded
  // explicitly here too.
  REQUIRE_TRUE(inputShape->size() > 1, 0,
               "MIRROR_PAD op: paddings shape (input 1) is required but was not provided");
  REQUIRE_TRUE(block.numI() > 0, 0, "MIRROR_PAD op: mode is required as IArg(0) but was not provided");
  auto inShapeInfo = inputShape->at(0);
  auto paddings = INPUT_VARIABLE(1);

  const int includeBorder = static_cast<bool>(INT_ARG(0)) ? 0 : 1;

  if (shape::isScalar(inShapeInfo)) {
    // Paddings used to be read with flat e<LongType>(0)/(1) with no check that it
    // actually holds 2 elements -- an out-of-range element read (NDArray::e throws on an
    // out-of-bounds flat index, but the un-checked call site gave no op-specific context).
    REQUIRE_TRUE(paddings->lengthOf() >= 2, 0,
                 "MIRROR_PAD op: paddings must have at least 2 elements for a scalar input, but got "
                 "length %i instead", paddings->lengthOf());
    sd::LongType len = 1 + paddings->e<sd::LongType>(0) + paddings->e<sd::LongType>(1);
    return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(len, ArrayOptions::dataType(inShapeInfo)));
  }

  int rank = shape::rank(inShapeInfo);
  const bool paddingsIsRank1 = shape::rank(inputShape->at(1)) == 1;

  // Same unchecked e<LongType>() reads as the scalar branch above, validated before
  // any ALLOCATE so a bad paddings shape fails via REQUIRE_TRUE's exception without first
  // leaking the workspace allocation below.
  if (paddingsIsRank1) {
    REQUIRE_TRUE(paddings->lengthOf() >= 2, 0,
                 "MIRROR_PAD op: a rank-1 paddings array must have at least 2 elements, but got "
                 "length %i instead", paddings->lengthOf());
  } else {
    REQUIRE_TRUE(paddings->sizeAt(0) >= rank, 0,
                 "MIRROR_PAD op: paddings must have one row per input dimension (%i), but got %i "
                 "instead", rank, paddings->sizeAt(0));
  }

  sd::LongType* outShapeInfo(nullptr);
  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);
  outShapeInfo[0] = rank;
  if (paddingsIsRank1) {
    for (int i = 0; i < rank; ++i) {
      outShapeInfo[i + 1] = shape::sizeAt(inShapeInfo, static_cast<sd::LongType>(i)) + paddings->e<sd::LongType>(0) + paddings->e<sd::LongType>(1);

    }
  } else {
    for (int i = 0; i < rank; ++i) {
      outShapeInfo[i + 1] = shape::sizeAt(inShapeInfo, static_cast<sd::LongType>(i)) + paddings->e<sd::LongType>(i, 0) + paddings->e<sd::LongType>(i, 1);

    }
  }

  ShapeUtils::updateStridesAndType(outShapeInfo, inShapeInfo, shape::order(inShapeInfo));

  auto outShapeInfoConstant = CONSTANT(outShapeInfo);
  RELEASE(outShapeInfo, block.getWorkspace());
  return SHAPELIST(outShapeInfoConstant);
}

}  // namespace ops
}  // namespace sd

#endif
