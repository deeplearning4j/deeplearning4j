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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 02.11.2017
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_reverse)

#include <ops/declarable/headers/transforms.h>
#include <helpers/StringMovement.h>
#include <ops/declarable/helpers/reverse.h>

namespace sd {
namespace ops {

namespace {

// helpers::reverse moves one element type: it dispatches on the source's dtype and writes that type through the
// output's buffer, so an output of another dtype received the source's bytes (a narrower one overran its buffer). Such
// an output -- reverse's INHERIT output typed like its integer axes, or reverse_bp's output, which takes x's dtype
// (DECLARE_SHAPE_FN(reverse_bp)) while the body moves eps -- is reversed in the source's dtype and converted once at
// the store, as the empty-axes copy (assign) converts. Equal dtypes keep the direct reverse.
void reverseNumbers(LaunchContext* context, NDArray* source, NDArray* output, std::vector<LongType>* axis) {
  if (output->dataType() == source->dataType()) {
    helpers::reverse(context, source, output, axis);
    return;
  }
  std::vector<LongType> shape;
  shape.reserve(static_cast<size_t>(source->rankOf()));
  for (int d = 0; d < source->rankOf(); d++) shape.push_back(source->sizeAt(d));
  NDArray reversed(source->ordering(), shape, source->dataType(), context);
  helpers::reverse(context, source, &reversed, axis);
  output->assign(&reversed);
}

// Strings move element by element (helpers/StringMovement.h): on each reversed axis (normalized by checkDimensions)
// coordinate c reads extent - 1 - c. In place, the source is read from a snapshot. Admission pairs a string source
// only with a string output (DataTypeAdmission.h admitOutputDataType); writeMapped re-encodes into the output's
// string dtype.
Status reverseStrings(const char* op, const char* movement, NDArray& source, NDArray& output,
                      const std::vector<LongType>& axis) {
  REQUIRE_TRUE(source.isSameShape(&output), 0, "%s: the output %s must have the input's shape %s", op,
               ShapeUtils::shapeAsString(&output).c_str(), ShapeUtils::shapeAsString(&source).c_str());
  const int rank = source.rankOf();
  std::vector<bool> reversed(static_cast<size_t>(rank), false);
  for (LongType a : axis) reversed[static_cast<size_t>(a)] = true;
  const LongType* extents = shape::shapeOf(source.shapeInfo());
  const LongType count = output.lengthOf();
  std::vector<LongType> map(static_cast<size_t>(count));
  LongType coords[SD_MAX_RANK];
  for (LongType o = 0; o < count; ++o) {
    strings::cCoordsOf(o, rank, extents, coords);
    for (int d = 0; d < rank; ++d)
      if (reversed[static_cast<size_t>(d)]) coords[d] = extents[d] - 1 - coords[d];
    map[static_cast<size_t>(o)] = strings::cIndexOf(rank, extents, coords);
  }
  strings::writeMapped(movement, source, output, map);
  return Status::OK;
}

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only). reverse and
// reverse_bp move one source operand. A call whose every output has the source's dtype moves FP8 codes bit for bit
// through byte views (STORAGE_COPY). Any other call converts at the store (reverseNumbers), which a byte view cannot
// express -- it holds codes, not values -- so its FP8 operands widen to FLOAT32 and each FP8 output rounds once
// (WIDEN_COMPUTE): a FLOAT32 eps into an FP8 output, an e4m3 eps into an e5m2 output, an FP8 x into an integer
// output. An output whose dtype is not known yet (UNKNOWN) does not decide the mode.
Fp8Legalization reverseFp8LegalizationOf(DataType source, const std::vector<DataType>& outputTypes) {
  for (DataType type : outputTypes)
    if (type != DataType::UNKNOWN && type != source) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

// reverse moves input 0.
Fp8Legalization reverseFp8Legalization(const std::vector<DataType>& inputTypes,
                                       const std::vector<DataType>& outputTypes, const std::vector<LongType>& iArgs,
                                       const std::vector<double>& tArgs, const std::vector<bool>& bArgs) {
  return reverseFp8LegalizationOf(inputTypes.empty() ? DataType::UNKNOWN : inputTypes.front(), outputTypes);
}

// reverse_bp moves eps, its last input in both forms: (x, eps) and (x, axes, eps).
Fp8Legalization reverseBpFp8Legalization(const std::vector<DataType>& inputTypes,
                                         const std::vector<DataType>& outputTypes, const std::vector<LongType>& iArgs,
                                         const std::vector<double>& tArgs, const std::vector<bool>& bArgs) {
  return reverseFp8LegalizationOf(inputTypes.empty() ? DataType::UNKNOWN : inputTypes.back(), outputTypes);
}

}  // namespace

CONFIGURABLE_OP_IMPL(reverse, 1, 1, true, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  if (output->isEmpty()) {
    // No-op
    return Status::OK;
  }

  std::vector<LongType> axis;

  if (block.width() > 1)
    axis = INPUT_VARIABLE(1)->template asVectorT<LongType>();
  else if (block.numI() > 0)
    axis = *block.getIArguments();

  if (axis.empty()) {  // do not perform reversion
    if (!block.isInplace()) output->assign(input);
  } else {
    // check the consistency of input dimensions to reverse along
    shape::checkDimensions(input->rankOf(), &axis);
    if (input->isS() || output->isS()) return reverseStrings("REVERSE op", "reverse (strings)", *input, *output, axis);
    reverseNumbers(block.launchContext(), input, output, &axis);
  }

  return Status::OK;
}

DECLARE_SYN(reverse_v2, reverse);

DECLARE_TYPES(reverse) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // The tensor form's axes (input 1) are a CONTROL input (ADR-0166 "Input roles"), read as numbers by the reverse
  // position program.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 2, 2);
  // An FP8 call reverses without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  // That holds when its output has input 0's dtype; a call whose output has another dtype converts at the store and
  // widens instead (reverseFp8Legalization).
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          reverseFp8Legalization);
  getOpDescriptor()->setAllowedInputTypes(0, ANY);
  getOpDescriptor()->setAllowedInputTypes(1, {INT32, INT64});
  getOpDescriptor()->setAllowedOutputTypes(0, INHERIT);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(reverse_bp, 2, 1, false, 0, -2) {
  auto input = INPUT_VARIABLE(0);
  auto eps = block.width() == 3 ? INPUT_VARIABLE(2) : INPUT_VARIABLE(1);

  auto output = OUTPUT_VARIABLE(0);
  std::vector<LongType> axis;

  if (block.width() == 3)
    axis = INPUT_VARIABLE(1)->template asVectorT<LongType>();
  else if (block.numI() > 0)
    axis = *block.getIArguments();

  if (axis.empty()) {  // reversion is not performed in this case
    output->assign(eps);
  } else {
    // check the consistency of input dimensions to reverse along
    shape::checkDimensions(input->rankOf(), &axis);
    // we just reverse back original array
    if (eps->isS() || output->isS())
      return reverseStrings("REVERSE_BP op", "reverse_bp (strings)", *eps, *output, axis);
    reverseNumbers(block.launchContext(), eps, output, &axis);
  }

  return Status::OK;
}

DECLARE_TYPES(reverse_bp) {
  // ADR-0203 section 2 (ruling 03d8e2b7): every output element is a copy of one eps element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // In the three-input form (x, axes, eps) the axes are a CONTROL input (ADR-0166 "Input roles"), which an FP8 call
  // hands the body as their FLOAT32 values; in (x, eps) input 1 is the gradient, which is data.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1}, 3, 3);
  // An FP8 call reverses eps without reading values: a bit-exact storage copy (OpDescriptor.h Fp8Legalization).
  // That holds when its output has eps's dtype; a call whose output has another dtype (x's, which the shape function
  // gives a framework-allocated output) converts at the store and widens instead (reverseBpFp8Legalization).
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          reverseBpFp8Legalization);
  // x (input 0 of both forms) is read only for its rank (checkDimensions), never moved: a SHAPE input (ADR-0166
  // "Input roles"). The output inherits what the body moves, eps.
  getOpDescriptor()->addInputRole(InputRole::SHAPE, {0}, 2, 3);
  // reverse_bp is pure data movement (it just reverses eps back along axis,
  // see helpers::reverse() below, which is templated over SD_COMMON_TYPES).
  // DECLARE_SHAPE_FN(reverse_bp) inherits input0's full shape info (dtype
  // included) via COPY_SHAPE, so the type contract here must say INHERIT --
  // not ALL_FLOATS -- or INT/LONG/BYTE/etc. inputs produce an output dtype
  // the descriptor itself declares as disallowed.
  getOpDescriptor()->setAllowedInputTypes(ANY);
  getOpDescriptor()->setAllowedOutputTypes(0, INHERIT);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

DECLARE_SHAPE_FN(reverse_bp) {
  auto in = inputShape->at(0);
  LongType *out;
  COPY_SHAPE(in, out);

  auto result = CONSTANT(out);
  delete[] out;
  return SHAPELIST(result);
}

}  // namespace ops
}  // namespace sd

#endif
