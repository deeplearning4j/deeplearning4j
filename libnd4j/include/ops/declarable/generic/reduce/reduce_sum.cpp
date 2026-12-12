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
// Created by george@skymind.io on 6/1/2018.
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/axis.h>

#if NOT_EXCLUDED(OP_reduce_sum)
namespace sd {
namespace ops {

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_sum, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);
  std::vector<sd::LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  } else if (block.getIArguments()->size())
    dimensions = *block.getIArguments();

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_SUM OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(item >= -input->shapeInfo()[0] && item < input->shapeInfo()[0], 0,
                 "REDUCE_SUM OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
                 input->rankOf(), input->rankOf(), item);

  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

#if !defined(SD_CUDA) && !defined(SD_VULKAN)
  // Zero-alloc, zero-ThreadPool packed-C last-axis fast path for small CPU reductions
  // (e.g. Q/K L2 normalization in Qwen3.5 decode/MTP): matches Loops.h reduceExec left-to-right
  // IEEE-754 summation order bit-for-bit without TadPack lookup or ThreadPool wake overhead.
  if (dimensions.size() == 1 && !input->isEmpty() && !output->isEmpty() &&
      input->dataType() == output->dataType() &&
      (input->dataType() == DataType::FLOAT32 || input->dataType() == DataType::DOUBLE) &&
      input->ordering() == 'c' && output->ordering() == 'c' &&
      !input->isView() && !output->isView() &&
      input->buffer() != output->buffer() &&
      input->rankOf() >= 2 && input->lengthOf() <= 65536) {
    const int rank = input->rankOf();
    const sd::LongType axis = dimensions[0] < 0 ? (dimensions[0] + rank) : dimensions[0];
    if (axis == rank - 1) {
      const sd::LongType rowLen = input->sizeAt(rank - 1);
      const sd::LongType numRows = output->lengthOf();
      if (rowLen > 0 && numRows > 0 && numRows * rowLen == input->lengthOf()) {
        bool xPackedC = (input->strideAt(rank - 1) == 1);
        sd::LongType expStride = rowLen;
        for (int d = rank - 2; d >= 0 && xPackedC; --d) {
          if (input->sizeAt(d) > 1 && input->strideAt(d) != expStride) xPackedC = false;
          expStride *= input->sizeAt(d);
        }
        const int zRank = output->rankOf();
        bool zPackedC = true;
        sd::LongType zExpStride = 1;
        for (int d = zRank - 1; d >= 0 && zPackedC; --d) {
          if (output->sizeAt(d) > 1 && output->strideAt(d) != zExpStride) zPackedC = false;
          zExpStride *= output->sizeAt(d);
        }
        if (xPackedC && zPackedC) {
          NDArray::preparePrimaryUse({output}, {input});
          if (input->dataType() == DataType::FLOAT32) {
            const float* xPtr = input->bufferAsT<float>();
            float* zPtr = output->bufferAsT<float>();
            for (sd::LongType r = 0; r < numRows; ++r) {
              const float* row = xPtr + r * rowLen;
              float s = 0.0f;
              for (sd::LongType i = 0; i < rowLen; ++i) s += row[i];
              zPtr[r] = s;
            }
          } else {
            const double* xPtr = input->bufferAsT<double>();
            double* zPtr = output->bufferAsT<double>();
            for (sd::LongType r = 0; r < numRows; ++r) {
              const double* row = xPtr + r * rowLen;
              double s = 0.0;
              for (sd::LongType i = 0; i < rowLen; ++i) s += row[i];
              zPtr[r] = s;
            }
          }
          NDArray::registerPrimaryUse({output}, {input});
          return sd::Status::OK;
        }
      }
    }
  }
#endif

  input->reduceAlongDimension(reduce::Sum, output, &dimensions, keepDims);

  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_sum) {
  bool keepDims = false;
  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  std::vector<sd::LongType> dimensions;
  if (block.width() > 1) {
    auto axesVector = INPUT_VARIABLE(1);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  } else if (block.getIArguments()->size())
    dimensions = *block.getIArguments();

  // Empty dimensions (no axes specified, whether via iArgs or an empty axis tensor)
  // means "reduce all dimensions" at the native level: falls through to
  // evalReduceShapeInfo, which returns scalar (keepDims=false) or an all-ones shape
  // (keepDims=true). TF's noop-on-empty-axis-tensor semantic is resolved at the
  // import layer (TensorflowReduceOps.kt's TFReduceSum), which emits sd.identity()
  // instead of ever calling this op with an empty axis tensor.

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_SUM OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
                 "REDUCE_SUM OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
                 inputShape->at(0)[0], inputShape->at(0)[0], item);

  return SHAPELIST(ShapeUtils::evalReduceShapeInfo(shape::order(inputShape->at(0)), &dimensions, inputShape->at(0),
                                                   keepDims, false, block.getWorkspace()));
}

DECLARE_TYPES(reduce_sum) {
  // An FP8 call reduces in FLOAT32 and rounds the result once (OpDescriptor.h Fp8Legalization).
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setSameMode(true)->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values via adjustAxis when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  getOpDescriptor()->setShapeValueInputs({1});
}

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(reduce_sum_bp, -1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  auto gradI = OUTPUT_VARIABLE(0);

  bool keepDims = false;
  auto dimensions = *block.getIArguments();

  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(input->rankOf(), axesVector, dimensions);
  }

  if (block.getBArguments()->size())
    keepDims = B_ARG(0);
  else if (block.getTArguments()->size())
    keepDims = (bool)T_ARG(0);

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(input->rankOf()), 0,
      "REDUCE_SUM_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -input->rankOf() && item < input->rankOf(), 0,
        "REDUCE_SUM_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        input->rankOf(), input->rankOf(), item);

  // *** calculations *** //

  // The broadcast reads gradO in gradI's type, so another type converts first.
  NDArray* castGradO = gradO->dataType() == gradI->dataType() ? nullptr : gradO->cast(gradI->dataType());
  if (castGradO != nullptr) gradO = castGradO;

  // A one-element gradO broadcasts as it is (REDUCED_AXES, the row's gradO
  // alignment); a squeezed one is reshaped to the keepDims shape first.
  if (!keepDims && gradO->lengthOf() > 1) {
    auto gradOShapeKeepDims =
        ShapeUtils::evalReduceShapeInfo(gradO->ordering(), &dimensions, *input, true, false, block.getWorkspace());
    std::vector<sd::LongType> shape =  ShapeUtils::pullShapeFromShapeInfo(
        gradOShapeKeepDims);
    auto r = gradO->reshape(gradO->ordering(),
                            shape);  // for example could be something like [a,b] -> [1,a,1,b]
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), r, gradI);
    delete r;
  } else
    gradI->applyTrueBroadcast(sd::BroadcastOpsTuple::Assign(), gradO, gradI);

  delete castGradO;
  return sd::Status::OK;
}

DECLARE_SHAPE_FN(reduce_sum_bp) {
  auto dimensions = *block.getIArguments();
  if (block.width() > 2) {
    auto axesVector = INPUT_VARIABLE(2);
    helpers::adjustAxis(shape::rank(inputShape->at(0)), axesVector, dimensions);
  }

  REQUIRE_TRUE(
      dimensions.size() <= static_cast<size_t>(inputShape->at(0)[0]), 0,
      "REDUCE_SUM_BP OP: the number of dimensions to reduce along must be <= input array rank, but got %i instead",
      dimensions.size());

  for (const auto& item : dimensions)
    REQUIRE_TRUE(
        item >= -inputShape->at(0)[0] && item < inputShape->at(0)[0], 0,
        "REDUCE_SUM_BP OP: the input dimension to reduce along must be in range [-%i, %i), but got %i instead !",
        inputShape->at(0)[0], inputShape->at(0)[0], item);


  return SHAPELIST(CONSTANT(inputShape->at(0)));
}

DECLARE_TYPES(reduce_sum_bp) {
  // The axes (input 2 of the three-input form) are read as numbers (ADR-0166 "Input roles")
  // and validated by DECLARE_SHAPE_FN, so 3-input calls key plans by the axes values.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {2}, 3);
  getOpDescriptor()->addShapeValueInputs({2}, 3);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD |
                               OP_TRAIT_VALUE_DEPENDENT_SHAPE);
}


}  // namespace ops
}  // namespace sd
#endif
