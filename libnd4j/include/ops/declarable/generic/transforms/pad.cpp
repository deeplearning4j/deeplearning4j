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
// @author Shyrma Yurii (iuriish@yahoo.com), created on 06.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_pad)

#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/transforms.h>

#include <numeric>

namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(pad, 2, 1, false, 0, 1) {
  // Shape-fn UB audit: paddings (input 1) used to be read unconditionally. The
  // declared NUM_IN=2/IARGS=1 are enforced by DeclarableOp::validateArguments/
  // validateNonEmptyInput on the full execute() path, but a direct shape-only probe of this op
  // (e.g. a coverage/parity harness calling calculateOutputShape in isolation) does not go
  // through that gate, so the read is guarded explicitly here too, matching the op's real
  // two-input contract.
  REQUIRE_TRUE(block.width() > 1, 0, "PAD op: paddings (input 1) is required but was not provided");
  // Shape-fn UB audit (consistency fix matching mirror_pad.cpp's own body guard): mode
  // (IArg(0)) used to be read unconditionally at every INT_ARG(0) call below. Guarded explicitly
  // here too, not just relying on the execute()-only validateArguments gate, so the contract holds
  // even on a path that calls this op body directly without going through that gate first.
  REQUIRE_TRUE(block.numI() > 0, 0, "PAD op: mode is required as IArg(0) but was not provided");
  auto input = INPUT_VARIABLE(0);
  auto paddings = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const int rank = input->rankOf();

  // input validation (zero heap allocation on hot path)
  if (paddings->rankOf() != 2 || paddings->sizeAt(0) != rank || paddings->sizeAt(1) != 2) {
    std::vector<sd::LongType> expectedPaddingsShape = {rank, 2};
    std::vector<sd::LongType>* currentPaddingsShape = paddings->getShapeAsVector();
    const std::string expStr = ShapeUtils::shapeAsString(expectedPaddingsShape);
    const std::string curStr = ShapeUtils::shapeAsString(*currentPaddingsShape);
    delete currentPaddingsShape;
    REQUIRE_TRUE(false, 0,
                 "PAD op: wrong shape of paddings array, expected is %s, but got %s instead !",
                 expStr.c_str(), curStr.c_str());
  }

  // Validate mode before touching padValue
  const int mode = INT_ARG(0);
  REQUIRE_TRUE(
      mode >= 0 && mode <= 2, 0,
      "PAD op: unknown padding mode, there are only three possible legal values -> 0,1,2, but got %i instead !",
      mode);

  NDArray padValue(input->dataType(), block.launchContext());

  // in case of REFLECT and SYMMETRIC modes paddings must obey additional shape requirements
  if (mode == 0) {  // CONSTANT mode
    if (block.width() > 2) {
      REQUIRE_TRUE(
          input->dataType() == INPUT_VARIABLE(2)->dataType(), 0,
          "PAD op: data types of input and padValue arrays should be the same but got %i and %i correspondingly !",
          input->dataType(), INPUT_VARIABLE(2)->dataType());
      auto get = INPUT_VARIABLE(2)->e(0);
      padValue.assign(&get);
    } else if (!block.getTArguments()->empty()) {
      // A number is no pad value for strings: they pad with a string (input 2) or the empty string.
      REQUIRE_TRUE(!input->isS(), 0,
                   "PAD op: a %s input pads with a string (input 2) or the empty string, not with the number given as "
                   "a T argument !",
                   DataTypeUtils::asString(input->dataType()).c_str());
      padValue = T_ARG(0);
    }
  } else if (mode == 1) {  // REFLECT mode
    for (int dim = 0; dim < rank; ++dim)
    REQUIRE_TRUE(paddings->e<sd::LongType>(dim, 0) <= (input->shapeOf()[dim] - 1) &&
                 paddings->e<sd::LongType>(dim, 1) <= (input->shapeOf()[dim] - 1),
                 0, "PAD op: wrong content of paddings array for REFLECT mode !");
  } else if (mode == 2) {  // SYMMETRIC mode
    for (int dim = 0; dim < rank; ++dim)
    REQUIRE_TRUE(paddings->e<sd::LongType>(dim, 0) <= input->shapeOf()[dim] &&
                 paddings->e<sd::LongType>(dim, 1) <= input->shapeOf()[dim],
                 0, "PAD op: wrong content of paddings array for SYMMETRIC mode !");
  }

  if (input->isS() || output->isS()) {
    // Strings move element by element (helpers/StringMovement.h). Output coordinate c on axis d reads input
    // coordinate c - before_d; outside the input, CONSTANT takes the fill (input 2's first string, "" without one),
    // REFLECT mirrors without repeating the edge and SYMMETRIC mirrors repeating it (the bounds checked above keep one
    // reflection within the input).
    NDArray* fill = mode == 0 && block.width() > 2 ? INPUT_VARIABLE(2) : nullptr;
    REQUIRE_TRUE(output->rankOf() == rank, 0, "PAD op: a rank-%i input pads into a rank-%i output, got rank %i", rank,
                 rank, output->rankOf());
    std::vector<LongType> before(static_cast<size_t>(rank));
    for (int d = 0; d < rank; ++d) before[d] = paddings->e<sd::LongType>(d, 0);
    const LongType* extents = shape::shapeOf(input->shapeInfo());
    const LongType count = output->lengthOf();
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    LongType coords[SD_MAX_RANK];
    for (LongType o = 0; o < count; ++o) {
      strings::cCoordsOf(o, rank, shape::shapeOf(output->shapeInfo()), coords);
      bool outside = false;
      for (int d = 0; d < rank && !outside; ++d) {
        LongType c = coords[d] - before[d];
        const LongType extent = extents[d];
        if (c < 0 || c >= extent) {
          if (mode == 0) {
            outside = true;
          } else if (mode == 1) {
            c = c < 0 ? -c : 2 * (extent - 1) - c;
          } else {
            c = c < 0 ? -c - 1 : 2 * extent - 1 - c;
          }
        }
        coords[d] = c;
      }
      if (outside) continue;
      map[static_cast<size_t>(o)].source = 0;
      map[static_cast<size_t>(o)].index = strings::cIndexOf(rank, extents, coords);
    }
    strings::writeMapped("pad (strings)", std::vector<NDArray*>{input}, *output, map, fill);
    return sd::Status::OK;
  }

  helpers::pad(block.launchContext(), mode, *input, *paddings, *output, padValue);

  return sd::Status::OK;
}

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's arguments only). Padding moves
// elements, so an FP8 call is a bit-exact storage copy -- except CONSTANT mode with a T-argument pad value, a number
// the byte view cannot encode, which computes in FLOAT32 and rounds once. A pad-value input (input 2) has the input's
// FP8 type and is copied as bytes.
static Fp8Legalization padFp8Legalization(const std::vector<DataType>& inputTypes,
                                          const std::vector<DataType>& outputTypes,
                                          const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                          const std::vector<bool>& bArgs) {
  const bool constantMode = !iArgs.empty() && iArgs[0] == 0;
  return constantMode && !tArgs.empty() ? Fp8Legalization::WIDEN_COMPUTE : Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(pad) {
  // ADR-0203 section 2: every output element is a copy of one input element or the pad fill.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          padFp8Legalization);
  getOpDescriptor()
      ->setAllowedInputTypes(0, sd::DataType::ANY)
      ->setAllowedInputTypes(1, {DataType::INT32, DataType::INT64})  // INT32 with TF
      ->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn always reads paddings from INPUT_VARIABLE(1); the constant value (input 2) is
  // only read by the EXECUTE body, not the shape fn.
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(pad) {
  // Shape-fn UB audit: same unconditional second-input read as the op body above,
  // but here it is the shape-only path itself (reachable in isolation from a shape-probe
  // caller, never gated by the execute()-only validateArguments/validateNonEmptyInput checks)
  // -- guard it directly instead of relying on a caller that may not exist on this path.
  REQUIRE_TRUE(inputShape->size() > 1, 0,
               "PAD op: paddings shape (input 1) is required but was not provided");
  // check shape of paddings
  auto inputShapeInfo = inputShape->at(0);
  auto paddingsShapeInfo = inputShape->at(1);
  auto paddings = INPUT_VARIABLE(1);
  const int rank = inputShapeInfo[0];
  if(rank < 0 || rank > SD_MAX_RANK) {
    THROW_EXCEPTION("PAD op: Bad shape buffer. Likely corrupt. Please ensure buffer was not deallocated.");
  }
  // paddings validation
  const std::vector<sd::LongType> expectedPaddingsShape = {rank, 2};
  const std::vector<sd::LongType> currentPaddingsShape = ShapeUtils::shapeAsVector(paddingsShapeInfo);
  REQUIRE_TRUE(expectedPaddingsShape == currentPaddingsShape, 0,
               "PAD op: wrong shape of paddings array, expected is %s, but got %s instead !",
               ShapeUtils::shapeAsString(expectedPaddingsShape).c_str(),
               ShapeUtils::shapeAsString(currentPaddingsShape).c_str());

  sd::LongType* outShapeInfo = nullptr;
  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(rank), sd::LongType);
  outShapeInfo[0] = rank;
  for (int i = 1; i <= rank; ++i)
    outShapeInfo[i] = inputShapeInfo[i] + paddings->e<sd::LongType>(i - 1, 0) + paddings->e<sd::LongType>(i - 1, 1);

  ShapeUtils::updateStridesAndType(outShapeInfo, inputShapeInfo, shape::order(inputShapeInfo));
  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(outShapeInfo)->primary());
  RELEASE(outShapeInfo, block.getWorkspace());
  return ret;
}

}  // namespace ops
}  // namespace sd

#endif
