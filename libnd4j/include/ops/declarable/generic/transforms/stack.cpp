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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 01.11.2017.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_stack)

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/stack.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(stack, -1, 1, false, 0, 0) {
  auto output = OUTPUT_VARIABLE(0);

  // no-op in case of empty output array
  if (output->isEmpty()) return Status::OK;

  const int numInputs = block.width();
  if (numInputs == 0) return Status::OK;

  auto input = INPUT_VARIABLE(0);
  int dim = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
  if (dim < 0) dim += input->rankOf() + 1;

  REQUIRE_TRUE(dim >= 0, 0,
               "STACK op: the input dimension parameter must be non-negative after normalization, but got %i!", dim);
  REQUIRE_TRUE(
      dim <= input->rankOf(), 0,
      "STACK op: the input dimension parameter must be <= rank of input arrays shapes (rank=%i), but got %i instead !",
      input->shapeOf(), dim);

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  if (numInputs <= 8 && !output->isS() && output->rankOf() == 1 && output->sizeAt(0) == numInputs &&
      output->stridesOf()[0] == 1 && !input->isEmpty() && input->rankOf() <= 1 && input->lengthOf() == 1) {
    const DataType outType = output->dataType();
    if (outType == DataType::INT64 || outType == DataType::INT32 || outType == DataType::FLOAT32 ||
        outType == DataType::DOUBLE) {
      NDArray* fastIn[8];
      bool fastOk = true;
      for (int i = 0; i < numInputs; ++i) {
        NDArray* arr = (i == 0) ? input : INPUT_VARIABLE(i);
        if (arr->isEmpty() || arr->rankOf() > 1 || arr->lengthOf() != 1 || arr->dataType() != outType) {
          fastOk = false;
          break;
        }
        fastIn[i] = arr;
      }
      if (fastOk) {
        if (outType == DataType::INT64) {
          auto* dst = output->bufferAsT<sd::LongType>();
          for (int i = 0; i < numInputs; ++i) dst[i] = fastIn[i]->bufferAsT<sd::LongType>()[0];
        } else if (outType == DataType::INT32) {
          auto* dst = output->bufferAsT<int32_t>();
          for (int i = 0; i < numInputs; ++i) dst[i] = fastIn[i]->bufferAsT<int32_t>()[0];
        } else if (outType == DataType::FLOAT32) {
          auto* dst = output->bufferAsT<float>();
          for (int i = 0; i < numInputs; ++i) dst[i] = fastIn[i]->bufferAsT<float>()[0];
        } else {
          auto* dst = output->bufferAsT<double>();
          for (int i = 0; i < numInputs; ++i) dst[i] = fastIn[i]->bufferAsT<double>()[0];
        }
        return Status::OK;
      }
    }
  }
#endif

  // Collect all input arrays and validate shapes in single pass
  std::vector<NDArray*> inArrs(numInputs);
  inArrs[0] = input;
  const sd::LongType* firstShape = input->shapeInfo();

  // Helper lambda to check if two shapes are compatible for stacking
  // Treats scalar [] and [1] as compatible (common in ONNX models)
  auto shapesCompatibleForStack = [](const sd::LongType* shapeA, const sd::LongType* shapeB) -> bool {
    // If shapes are equal, they're compatible
    if (shape::equalsSoft(shapeA, shapeB)) return true;

    // Check if one is scalar and other is [1] - treat as compatible
    int rankA = shape::rank(shapeA);
    int rankB = shape::rank(shapeB);
    sd::LongType lengthA = shape::length(shapeA);
    sd::LongType lengthB = shape::length(shapeB);

    // Both must have length 1 (scalar or [1] tensor)
    if (lengthA == 1 && lengthB == 1) {
      // Allow scalar vs [1] compatibility
      if ((rankA == 0 && rankB == 1) || (rankA == 1 && rankB == 0)) {
        return true;
      }
    }

    return false;
  };

  for (int i = 1; i < numInputs; ++i) {
    inArrs[i] = INPUT_VARIABLE(i);
    REQUIRE_TRUE(shapesCompatibleForStack(firstShape, inArrs[i]->shapeInfo()), 0,
                 "STACK op: the shapes of all input arrays must be the same or compatible (scalar vs [1])!");
  }

  // empty arrays are a no op
  if (!inArrs[0]->isEmpty())
    helpers::stack(block.launchContext(), inArrs, *output, dim);

  return Status::OK;
}
DECLARE_SYN(pack, stack);
DECLARE_SYN(Pack, stack);

// FP8 legalization policy (OpDescriptor.h Fp8LegalizationFn: a function of the call's dtypes only). A call whose
// inputs and output all have one dtype moves bytes: a bit-exact storage copy. Any other call converts
// (helpers::stack Assigns an input of another dtype into the output's), and a UINT8 view of an FP8 operand would be
// converted as its integer code, so FP8 operands widen to FLOAT32 and an FP8 output rounds once.
static Fp8Legalization stackFp8Legalization(const std::vector<DataType>& inputTypes,
                                            const std::vector<DataType>& outputTypes,
                                            const std::vector<LongType>& iArgs, const std::vector<double>& tArgs,
                                            const std::vector<bool>& bArgs) {
  if (inputTypes.empty()) return Fp8Legalization::STORAGE_COPY;
  const DataType common = inputTypes[0];
  for (DataType type : inputTypes)
    if (type != common) return Fp8Legalization::WIDEN_COMPUTE;
  for (DataType type : outputTypes)
    if (type != common) return Fp8Legalization::WIDEN_COMPUTE;
  return Fp8Legalization::STORAGE_COPY;
}

DECLARE_TYPES(stack) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setFp8LegalizationFn({Fp8Legalization::STORAGE_COPY, Fp8Legalization::WIDEN_COMPUTE},
                                          stackFp8Legalization);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setAllowedOutputTypes(ANY);
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STACK);
}

DECLARE_SHAPE_FN(stack) {
  // check whether input dimension is within rank range
  auto inShapeInfo = inputShape->at(0);

  int rank = shape::rank(inShapeInfo);
  int dim = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
  if (dim < 0) dim += rank + 1;

  REQUIRE_TRUE(dim >= 0, 0,
               "STACK op: the input dimension parameter must be non-negative after normalization, but got %i!", dim);
  REQUIRE_TRUE(
      dim <= inShapeInfo[0], 0,
      "STACK op: the input dimension parameter must be <= rank of input arrays shapes (rank=%i), but got %i instead !",
      inShapeInfo[0], dim);


  // the rank of output ShapeInfo is larger by one compared to input ShapeInfo
  std::vector<LongType> outShape(inShapeInfo + 1, inShapeInfo + 1 + rank);

  // insert (int) block.width() at dim position of input shape to get output shape
  outShape.insert(outShape.begin() + LongType(dim), (LongType)block.width());
  auto ret = SHAPELIST(ConstantShapeHelper::getInstance().bufferForShapeInfo(ArrayOptions::dataType(inShapeInfo),
                                                                             shape::order(inShapeInfo),
                                                                             outShape)->primary());
  return ret;
}

}  // namespace ops
}  // namespace sd

#endif
