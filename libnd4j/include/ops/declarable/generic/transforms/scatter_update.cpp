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
#if NOT_EXCLUDED(OP_scatter_update)

#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/transforms.h>

namespace sd {
namespace ops {
/**
 * scatter update operation
 *
 * IArgs map:
 * IArgs[0] - update operation: 0 - add; 1 - sub; 2 - mul; 3 - div; 4 - rsub; 5 - rdiv; 6 - assign
 * IArgs[1] - number of dimensions
 * IArgs[...] - dimensions
 * IArgs[...] - number of indices
 * IArgs[...] - indices
 *
 * The contract (CUDA helpers/cuda/scatter_update.cu is the reference; CPU and Vulkan match it):
 *  - the TAD dimensions are resolved per operand by ConstantTadHelper::tadForDimensions: no
 *    dimensions or the lone -1 / SD_MAX_INT sentinel = the whole array (one TAD); a negative
 *    dimension counts from the end of THAT operand's rank; repeats collapse; a rank-0 operand
 *    is one scalar TAD; TADs are numbered in C order over the remaining (outer) dimensions;
 *  - entry e applies updates TAD e to operand TAD indices[e], element k of one paired with
 *    element k of the other in C order over each TAD's own shape (shapes may differ when the
 *    lengths agree); one target's entries apply in ascending entry order;
 *  - a declared index count <= 0, an unknown op code or a TAD length mismatch leaves z = operand;
 *  - malformed IArgs, an empty operand, an index outside [0, operand TADs) or more indices than
 *    update TADs raise before anything is written, so a rejected call leaves z untouched.
 */
CONFIGURABLE_OP_IMPL(scatter_update, -2, 1, true, 0, -2) {
  //NOTE: DO NOT USE. USE scatter_upd instead.
  auto operand = INPUT_VARIABLE(0);
  auto updates = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  // No updates: z is the operand alone (the op runs on empty inputs, EMPTY_EXECUTE; an empty z
  // has nothing to write). An empty operand with non-empty updates still raises below.
  if (updates->isEmpty()) {
    if (!block.isInplace() && !output->isEmpty()) output->assign(operand);
    return Status::OK;
  }

  const std::vector<LongType>* intArgs = block.getIArguments();
  const LongType numArgs = static_cast<LongType>(intArgs->size());
  REQUIRE_TRUE(numArgs >= 2, 0,
               "SCATTER_UPDATE OP: IArgs need an op code and a TAD dimension count, but got %lld IArgs !",
               static_cast<long long>(numArgs));
  const LongType numOfDims = (*intArgs)[1];
  REQUIRE_TRUE(numOfDims >= 0 && numOfDims <= numArgs - 3, 0,
               "SCATTER_UPDATE OP: IArgs declare %lld TAD dimensions but do not hold them and the index count "
               "(%lld IArgs) !",
               static_cast<long long>(numOfDims), static_cast<long long>(numArgs));
  // String updates of another string dtype are re-encoded into the output's (strings::writeMapped).
  REQUIRE_TRUE(updates->dataType() == operand->dataType() || (updates->isS() && operand->isS()), 0,
               "SCATTER_UPDATE OP: updates and operand must have one data type, but got %s and %s !",
               DataTypeUtils::asString(updates->dataType()).c_str(),
               DataTypeUtils::asString(operand->dataType()).c_str());
  REQUIRE_TRUE(!operand->isEmpty(), 0, "SCATTER_UPDATE OP: the operand is empty but the updates are not !");

  std::vector<LongType> tadDimensions(intArgs->begin() + 2, intArgs->begin() + 2 + numOfDims);
  // tadForDimensions raises for a dimension outside an operand's rank.
  auto packX = ConstantTadHelper::getInstance().tadForDimensions(operand->shapeInfo(), &tadDimensions);
  auto packY = ConstantTadHelper::getInstance().tadForDimensions(updates->shapeInfo(), &tadDimensions);

  const LongType numOfInd = (*intArgs)[2 + numOfDims];
  if (numOfInd > 0) {
    REQUIRE_TRUE(numOfInd <= numArgs - 3 - numOfDims, 0,
                 "SCATTER_UPDATE OP: scatterUpdate: IArgs hold fewer indices than declared (%lld) !",
                 static_cast<long long>(numOfInd));
    REQUIRE_TRUE(packY->numberOfTads() >= numOfInd, 0,
                 "SCATTER_UPDATE OP: scatterUpdate: updates have fewer sub-arrays (%lld) than indices (%lld) !",
                 static_cast<long long>(packY->numberOfTads()), static_cast<long long>(numOfInd));
    const LongType xTads = packX->numberOfTads();
    for (LongType e = 0; e < numOfInd; e++) {
      const LongType index = (*intArgs)[3 + numOfDims + e];
      REQUIRE_TRUE(index >= 0 && index < xTads, 0,
                   "SCATTER_UPDATE OP: scatterUpdate: index %lld is outside the operand's sub-array range [0, %lld) !",
                   static_cast<long long>(index), static_cast<long long>(xTads));
    }
  }

  if (operand->isS() || updates->isS() || output->isS()) {
    // Strings have no arithmetic: they move by assign (op code 6) only, and an arithmetic op code is refused before
    // anything is written.
    const LongType opCode = (*intArgs)[0];
    REQUIRE_TRUE(opCode < 0 || opCode > 5, 0,
                 "SCATTER_UPDATE OP: op code %lld is arithmetic and strings have none: strings move by assign (op "
                 "code 6) only !",
                 static_cast<long long>(opCode));
    REQUIRE_TRUE(output->isSameShape(operand), 0, "SCATTER_UPDATE OP: the output %s must have the operand's shape %s !",
                 ShapeUtils::shapeAsString(output).c_str(), ShapeUtils::shapeAsString(operand).c_str());
    // z starts as the operand (source 0). Entry e then moves updates TAD e (source 1) into operand TAD indices[e],
    // element k to element k in C order over each TAD's own shape, in ascending entry order (a later entry naming the
    // same TAD wins). String storage is dense 'c' at offset 0 (ADR 0198), so a TAD element's offset is its C index.
    // An unknown op code, no indices or a TAD length mismatch leave z = operand, as for numbers.
    const LongType count = output->lengthOf();
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    for (LongType o = 0; o < count; ++o) {
      map[static_cast<size_t>(o)].source = 0;
      map[static_cast<size_t>(o)].index = o;
    }
    const LongType* xTad = packX->primaryShapeInfo();
    const LongType* yTad = packY->primaryShapeInfo();
    const LongType tadLength = shape::length(xTad);
    if (opCode == 6 && numOfInd > 0 && tadLength == shape::length(yTad)) {
      const int xRank = shape::rank(xTad);
      const int yRank = shape::rank(yTad);
      LongType xCoords[SD_MAX_RANK];
      LongType yCoords[SD_MAX_RANK];
      for (LongType e = 0; e < numOfInd; ++e) {
        const LongType target = (*intArgs)[3 + numOfDims + e];
        const LongType xBase = packX->primaryOffsets()[target];
        const LongType yBase = packY->primaryOffsets()[e];
        for (LongType k = 0; k < tadLength; ++k) {
          strings::cCoordsOf(k, xRank, shape::shapeOf(xTad), xCoords);
          strings::cCoordsOf(k, yRank, shape::shapeOf(yTad), yCoords);
          LongType xAt = 0;
          LongType yAt = 0;
          COORDS2INDEX(xRank, shape::stride(xTad), xCoords, xAt);
          COORDS2INDEX(yRank, shape::stride(yTad), yCoords, yAt);
          map[static_cast<size_t>(xBase + xAt)].source = 1;
          map[static_cast<size_t>(xBase + xAt)].index = yBase + yAt;
        }
      }
    }
    strings::writeMapped("scatter_update (strings)", std::vector<NDArray*>{operand, updates}, *output, map);
    return Status::OK;
  }

  // Validated: seed z with the operand, then apply the updates to z. The operand itself is
  // never modified out of place.
  if (!block.isInplace()) output->assign(operand);
  if (numOfInd > 0) helpers::scatterUpdate(block.launchContext(), *output, *updates, intArgs);

  return Status::OK;
}
DECLARE_SYN(scatterupdate, scatter_update);

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's arguments only). Op code 6
// assigns the updates, a bit-exact storage copy; op codes 0-5 (add, sub, mul, div, rsub, rdiv in helpers::scatterUpdate)
// compute, in FLOAT32 rounded once.
static Fp8Legalization scatterUpdateFp8Legalization(const std::vector<DataType>& inputTypes,
                                                    const std::vector<DataType>& outputTypes,
                                                    const std::vector<LongType>& iArgs,
                                                    const std::vector<double>& tArgs,
                                                    const std::vector<bool>& bArgs) {
  return !iArgs.empty() && iArgs[0] != 6 ? Fp8Legalization::WIDEN_COMPUTE : Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(scatter_update) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          scatterUpdateFp8Legalization); getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT); }
}  // namespace ops
}  // namespace sd

#endif
