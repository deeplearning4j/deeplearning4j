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
// Created to use with batched tensor by GS <sgazeos@gmail.com> 3/27/2018
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/sequence_mask.h>
#if NOT_EXCLUDED(OP_sequence_mask)
namespace sd {
namespace ops {
// mask[..., j] = j < lengths[...]. The width of the mask is decided in one place, the shape function: the second
// input (the maximum length) or, without one, the first integer argument. Only an omitted maximum is inferred from
// the lengths: an explicit maximum truncates longer rows, including a maximum of zero. The
// helpers take the width from the output, so the execution cannot disagree with the shape (it used the position of the
// longest length, or an integer argument that the shape function reads as the data type).
CUSTOM_OP_IMPL(sequence_mask, 1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const LongType width = output->sizeAt(output->rankOf() - 1);
  REQUIRE_TRUE(output->lengthOf() == input->lengthOf() * width, 0,
               "sequence_mask: the output should have the shape of the input and one more dimension, but its length is "
               "%lld for %lld lengths of width %lld.",
               static_cast<long long>(output->lengthOf()), static_cast<long long>(input->lengthOf()),
               static_cast<long long>(width));

  helpers::sequenceMask(block.launchContext(), input, output, static_cast<int>(width));

  return Status::OK;
}

DECLARE_SHAPE_FN(sequence_mask) {
  LongType* outShapeInfo = nullptr;
  auto in = inputShape->at(0);
  int outRank = shape::rank(in) + 1;
  auto input = INPUT_VARIABLE(0);
  auto dtype = BOOL;
  LongType maxInd = 0;
  if (block.numD() > 0) dtype = D_ARG(0);

  if (block.width() > 1) {
    auto maxlen = INPUT_VARIABLE(1);
    REQUIRE_TRUE(maxlen->lengthOf() == 1, 0, "sequence_mask: maxlen must contain exactly one element");
    maxInd = maxlen->e<LongType>(0);
    if (block.numI() > 0) dtype = (DataType)INT_ARG(0);
  } else if (block.numI() > 0) {
    maxInd = INT_ARG(0);
    if (block.numI() > 1) dtype = (DataType)INT_ARG(1);  // to work with legacy code
  } else if (input->lengthOf() > 0) {
    // Infer only when maxlen is absent. Reducing runtime lengths even when a
    // maximum was supplied used to turn a width-6 mask with a 5e9 length into
    // a 100 GB allocation, instead of producing six true entries for that row.
    maxInd = input->e<LongType>(input->argMax());
    if (maxInd < 0) maxInd = 0;
  }
  REQUIRE_TRUE(maxInd >= 0, 0, "sequence_mask: maxlen must be nonnegative, got %lld",
               static_cast<long long>(maxInd));

  const LongType lastDimension = maxInd;
  ALLOCATE(outShapeInfo, block.getWorkspace(), shape::shapeInfoLength(outRank), sd::LongType);
  outShapeInfo[0] = outRank;
  for (LongType i = 0; i < outRank - 1; ++i) outShapeInfo[i + 1] = shape::sizeAt(in, i);
  outShapeInfo[outRank] = lastDimension;

  ShapeUtils::updateStridesAndType(outShapeInfo, dtype, shape::order(in));

  auto outputShapeInfo = CONSTANT(outShapeInfo);
  RELEASE(outShapeInfo, block.getWorkspace());
  return SHAPELIST(outputShapeInfo);
}

DECLARE_TYPES(sequence_mask) {
  // An FP8 output is written in FLOAT32 and rounded once (0 and 1 are exact; OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  // VALUE_DEPENDENT_SHAPE: the shape fn (above) fully resolves the output's last dimension
  // before the op runs, either copied from the supplied maxlen (tensor or iArg) or by
  // scanning the full lengths input (input->e(argMax(input))) -- the extent is always known
  // pre-launch, never discovered only after the kernel runs, so this is not an
  // OP_TRAIT_DYNAMIC_OUTPUT_SIZE row (that trait's GROW/SHRINK contract -- ADR-0144,
  // DynamicOutputExtents.h -- is for Where/Unique/listdiff's post-launch element count).
  // Every compiled lane's data-dependent-extent admission gate (RowDispatchTemplates.h)
  // therefore sizes this row from the shape fn's own resolved output, the same way
  // pad/mirror_pad's VALUE_DEPENDENT_SHAPE paddings operand already does.
  getOpDescriptor()->addTraits(OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE | OP_TRAIT_DATA_DEPENDENT);
  // Every numeric and BOOL mask type is written (FP8 through the WIDEN_COMPUTE legalization above). A string type is
  // not a mask type: string<->numeric is never converted, so it is refused at admission, as cast refuses it, rather
  // than advertised and then crashing in the helper's selector.
  getOpDescriptor()->setAllowedInputTypes({ALL_INTS})->setAllowedOutputTypes({ALL_INTS, ALL_FLOATS, BOOL});
  // Shape fn reads INPUT_VARIABLE(0) when inferring maxlen, or INPUT_VARIABLE(1)
  // when maxlen is supplied as a tensor.
  getOpDescriptor()->setShapeValueInputs({0, 1});
  // The lengths tensor is read by the kernel from device memory.
  getOpDescriptor()->setHostReadInputs({});
}
}  // namespace ops
}  // namespace sd
#endif
