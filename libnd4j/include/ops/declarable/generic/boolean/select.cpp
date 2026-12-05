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
//  @author raver119@gmail.com
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_select)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/boolean.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/where.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(select, 3, 1, false, 0, 0) {
  auto cond = INPUT_VARIABLE(0);
  auto x = INPUT_VARIABLE(1);
  auto y = INPUT_VARIABLE(2);
  //TODO: for some reason y being empty
  //should not necessarily yield an empty result
  //the loss test I'm currently dealing with seems
  //to need to output a value yet it ends up being empty.
  //we need to figure out why
  if(x->isEmpty() || y->isEmpty() || cond->isEmpty()) {
    return Status::OK;
  }
  auto z = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(x->isSameShape(y) && x->isSameShape(z), 0,
               "Select: x, y and output must share one shape, but got %s, %s and %s",
               ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str(),
               ShapeUtils::shapeAsString(z).c_str());
  // String operands of different string dtypes are re-encoded into the output's (strings::writeMapped).
  REQUIRE_TRUE((x->dataType() == y->dataType() && z->dataType() == x->dataType()) || (x->isS() && y->isS() && z->isS()), 0,
               "Select: x, y and output must share one data type, but got %s, %s and %s",
               DataTypeUtils::asString(x->dataType()).c_str(), DataTypeUtils::asString(y->dataType()).c_str(),
               DataTypeUtils::asString(z->dataType()).c_str());
  // A scalar x is one slice, so either form reads cond's single flag.
  const bool perElement = cond->isSameShape(x);
  const LongType slices = x->isScalar() ? 1 : x->sizeAt(0);
  REQUIRE_TRUE(perElement || cond->lengthOf() == slices, 0,
               "Select: condition %s must have x's shape %s or hold one flag per dim-0 slice (%lld)",
               ShapeUtils::shapeAsString(cond).c_str(), ShapeUtils::shapeAsString(x).c_str(),
               static_cast<long long>(slices));

  if (x->isS() || y->isS() || z->isS()) {
    // Strings move element by element (helpers/StringMovement.h): element o takes x's or y's element o as cond's flag
    // (per element, or the flag of o's dim-0 slice) is nonzero or zero, read as _whereElementWise reads it.
    const LongType count = z->lengthOf();
    const LongType perSlice = count / slices;
    std::vector<strings::SourceElement> map(static_cast<size_t>(count));
    for (LongType o = 0; o < count; ++o) {
      const bool takeX = cond->e<bool>(perElement ? o : o / perSlice);
      map[static_cast<size_t>(o)].source = takeX ? 0 : 1;
      map[static_cast<size_t>(o)].index = o;
    }
    strings::writeMapped("select (strings)", std::vector<NDArray*>{x, y}, *z, map);
    return Status::OK;
  }

  // The artifact owns the write domain: CPU uses primary buffers, CUDA enqueues
  // the same selection on the context stream (including warmup and capture).
  helpers::_whereElementWise(block.launchContext(), *cond, *x, *y, *z, !perElement);

  return Status::OK;
}

DECLARE_SHAPE_FN(select) {
  auto inShape = inputShape->at(1);
  return SHAPELIST(CONSTANT(inShape));
}

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only). x and y reach the
// output without being read as numbers, so a call whose x, y and output share one dtype is a bit-exact storage copy.
// The condition is read as a truth value, which a byte view reads wrongly (-0 is the nonzero byte 0x80), and a call
// that converts between dtypes converts values: both widen FP8 to FLOAT32 and round an FP8 output once.
static Fp8Legalization selectFp8Legalization(const std::vector<DataType>& inputTypes,
                                             const std::vector<DataType>& outputTypes,
                                             const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                             const std::vector<bool>& bArgs) {
  if (inputTypes.size() < 3) return Fp8Legalization::WIDEN_COMPUTE;
  const DataType condition = inputTypes[0];
  if (condition == DataType::FLOAT8 || condition == DataType::FLOAT8_E5M2) return Fp8Legalization::WIDEN_COMPUTE;
  const DataType value = inputTypes[1];
  if (inputTypes[2] != value) return Fp8Legalization::WIDEN_COMPUTE;
  for (DataType type : outputTypes)
    if (type != value) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(select) {
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          selectFp8Legalization);
  getOpDescriptor()
      ->setAllowedInputTypes(0, ANY)  // bool; see where.cpp DECLARE_TYPES(Where) and
                                       // _whereElementWise's shared `cond != (C)0` dispatch
      ->setAllowedInputTypes(1, ANY)
      ->setAllowedInputTypes(2, ANY)
      ->setAllowedOutputTypes(1, INHERIT)
      ->addTraits(OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}
}  // namespace ops
}  // namespace sd

#endif
