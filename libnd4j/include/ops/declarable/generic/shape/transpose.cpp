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
// @author raver119@gmail.com
// @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_transpose)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/shape.h>

namespace sd {
namespace ops {

namespace {
// String storage holds element i at header slot i, its C-order logical index, and every string reader ignores strides
// (helpers/StringStorage.h): a transposed layout over the input's storage would read every element from its old slot.
// A string output is a dense 'c' copy the op body writes, declared NEEDS_COPY so neither an allocator
// (CustomOp.initializeOutputs, InferenceSession) nor the DSP executor aliases it to the input.
LongType* denseStringOutputShape(LongType* permutedShapeInfo) {
  const LongType* extents = shape::shapeOf(permutedShapeInfo);
  const std::vector<LongType> permutedShape(extents, extents + shape::rank(permutedShapeInfo));
  auto* dense =
      ConstantShapeHelper::getInstance().createShapeInfo(ArrayOptions::dataType(permutedShapeInfo), 'c', permutedShape);
  return ConstantShapeHelper::getInstance().bufferForShapeInfoWithNeedsCopy(dense)->primary();
}
}  // namespace

//////////////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(transpose, 1, 1, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto z = OUTPUT_VARIABLE(0);

  // Special case: empty.reshape(<other empty shape>) -> return empty
  if (x->isEmpty()) {
    REQUIRE_TRUE(z->isEmpty(), 0, "TRANSPOSE OP: when input is empty, output must also be empty");
    return Status::OK;  // No op
  }

  NDArray* castedPermute = nullptr;
  std::vector<LongType> permutationVector;
  if (block.width() > 1) {
    // Read permutation indices using bulk host sync — avoids per-element GPU->CPU copies.
    permutationVector = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
  } else {
    permutationVector = *block.getIArguments();
  }

  // String storage holds element i at header slot i, its C-order logical index, and every reader ignores strides
  // (helpers/StringStorage.h): a transposed string array is a copy in its own order, never a view of x's storage.
  if (x->isS() || z->isS()) {
    REQUIRE_TRUE(x->isS() && z->isS(), 0,
                 "TRANSPOSE OP: strings and numbers do not convert into each other, got %s into %s",
                 DataTypeUtils::asString(x->dataType()).c_str(), DataTypeUtils::asString(z->dataType()).c_str());
    std::vector<LongType> permutation = permutationVector;
    if (permutation.empty()) {
      for (int dimension = x->rankOf() - 1; dimension >= 0; --dimension) permutation.push_back(dimension);
    }
    REQUIRE_TRUE(static_cast<LongType>(permutation.size()) == x->rankOf(), 0,
                 "TRANSPOSE OP: a permutation of %i axes for a rank-%i string array",
                 static_cast<int>(permutation.size()), x->rankOf());
    bool identity = true;
    for (size_t d = 0; d < permutation.size(); ++d) identity = identity && permutation[d] == static_cast<LongType>(d);
    if (x->dataBuffer() == z->dataBuffer()) {
      REQUIRE_TRUE(identity, 0,
                   "TRANSPOSE OP: the %s output shares the input's storage, but a transposed string array is a copy, "
                   "not a view of its input",
                   DataTypeUtils::asString(z->dataType()).c_str());
      return Status::OK;
    }
    if (identity) {
      z->assign(x);
    } else {
      NDArray *permuted = x->permute(permutation, true, false);
      z->assign(permuted);
      delete permuted;
    }
    return Status::OK;
  }

  if (permutationVector.size() == 0) {
    NDArray *t = x->transpose();
    z->assign(t);
    // FIXED: transpose() returns a view - only delete if not a view
    if (t != nullptr && !t->isView()) {
      delete t;
    }
    if (castedPermute != nullptr) delete castedPermute;
    return Status::OK;
  }

  bool isPermuteNecessary = false;

  int rank = permutationVector.size();
  //handles empty permute vector case as well as case where array rank and permute vector rank
  //are different
  for (LongType i = 0; i < rank; ++i) {
    if (permutationVector[i] != i) {
      isPermuteNecessary = true;
      break;
    }
  }
  if(!isPermuteNecessary) {
    z->assign(x);
    return Status::OK;
  }

  // permute() returns a heap view object; it does not own x's buffer, and the assign is its only use.
  NDArray *permuted = x->permute(permutationVector, false, false);
  z->assign(permuted);
  delete permuted;

  if (castedPermute != nullptr) delete castedPermute;
  return Status::OK;
}

DECLARE_TYPES(transpose) {
  // ADR-0203 section 2: every output element is a copy of one input element.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  getOpDescriptor()->setAllowedInputTypes(ANY)->setSameMode(true);
  getOpDescriptor()->addTraits(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_DATA_MOVEMENT |
                               OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (permutation) values when wired as a tensor
  // (block.width() > 1); the iArgs-only invocation (width==1) is excluded by the
  // natural numInputs gating in hasShapeValueInputs()/usesInputValuesForShape().
  getOpDescriptor()->setShapeValueInputs({1});
}

DECLARE_SHAPE_FN(transpose) {
  auto x = INPUT_VARIABLE(0);
  const LongType rank = x->rankOf();

  if(rank < 1)
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(x->dataType()));
  std::vector<LongType> permutationVector;
  if (block.width() > 1) {
    // Read permutation indices using bulk host sync — avoids per-element GPU->CPU copies.
    permutationVector = ShapeUtils::readIntParams(INPUT_VARIABLE(1));
  } else {
    permutationVector = *block.getIArguments();
  }

  if (permutationVector.size() == 0) {
    auto temp = ShapeUtils::evalTransposeShapeInfo(*x, nullptr, false);
    if (x->isS()) {
      auto dense = denseStringOutputShape(temp);
      RELEASE(temp, nullptr);
      return SHAPELIST(dense);
    }
    ArrayOptions::setPropertyBit(temp, ARRAY_COPY_OFFSET_INPUT_0);
    auto ret = ConstantShapeHelper::getInstance().createFromExisting(temp);
    RELEASE(temp, nullptr);
    return SHAPELIST(ret);
  }


  bool isPermuteNecessary = false;

  if(permutationVector.size() == static_cast<size_t>(rank))
    for (LongType i = 0; i < rank; ++i) {
      if (permutationVector[i] != i) {
        isPermuteNecessary = true;
        break;
      }
    }

  if(!isPermuteNecessary) {
    //note: do not deallocate this buffer. they are kept around.
    auto permEvalShapeInfo = ConstantShapeHelper::getInstance().createFromExisting(inputShape->at(0));
    return SHAPELIST(permEvalShapeInfo);
  }


  if(x->isEmpty()) {
    // For empty arrays, create shape with ARRAY_EMPTY flag set
    auto permEvalShapeInfo = ShapeUtils::evalPermShapeInfo(permutationVector.data(), x->rankOf(), x, nullptr, false);
    ArrayOptions::setPropertyBit(permEvalShapeInfo, ARRAY_EMPTY);
    auto ret = ConstantShapeHelper::getInstance().bufferForShapeInfo(permEvalShapeInfo)->primary();
    RELEASE(permEvalShapeInfo, nullptr);
    return SHAPELIST(ret);
  }

  // Non-empty case: preserve the exact zero-copy view layout.
  auto permEvalShapeInfo =
      ShapeUtils::evalPermShapeInfo(permutationVector.data(), x->rankOf(), x, nullptr, false);
  if (x->isS()) {
    auto dense = denseStringOutputShape(permEvalShapeInfo);
    RELEASE(permEvalShapeInfo, nullptr);
    return SHAPELIST(dense);
  }
  ArrayOptions::setPropertyBit(permEvalShapeInfo, ARRAY_COPY_OFFSET_INPUT_0);
  auto ret = ConstantShapeHelper::getInstance().createFromExisting(permEvalShapeInfo);
  RELEASE(permEvalShapeInfo, nullptr);
  return SHAPELIST(ret);
}

}  // namespace ops
}  // namespace sd

#endif
