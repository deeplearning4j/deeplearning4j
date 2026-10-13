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

#include <ops/declarable/OwnedOutputShapes.h>

#include <array/ArrayOptions.hXX>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/shape.h>

namespace sd {
namespace ops {

// True when the non-unit dimensions are laid out exactly as a dense c (or f) array,
// so the strides address [0, length) and a length-sized buffer backs every element.
static bool hasDenseStrides(const LongType* shapeInfo, bool cOrder) {
  const int rank = static_cast<int>(shape::rank(shapeInfo));
  const LongType* dims = shape::shapeOf(shapeInfo);
  const LongType* strides = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int k = 0; k < rank; k++) {
    const int d = cOrder ? rank - 1 - k : k;
    if (dims[d] == 1) continue;
    if (strides[d] != expected) return false;
    expected *= dims[d];
  }
  return true;
}

LongType* ownedOutputShapeInfo(LongType* shapeInfo) {
  if (shapeInfo == nullptr) return nullptr;
  auto& shapeHelper = ConstantShapeHelper::getInstance();

  // Copy-offset outputs alias an input buffer by contract; their strides index that buffer.
  if (shape::isEmptyConst(shapeInfo) || ArrayOptions::hasAnyCopyOffset(shapeInfo)) {
    return shapeHelper.createFromExisting(shapeInfo);
  }

  if (hasDenseStrides(shapeInfo, true) || hasDenseStrides(shapeInfo, false)) {
    if (!ArrayOptions::hasPropertyBitSet(shapeInfo, ARRAY_IS_VIEW)) {
      return shapeHelper.createFromExisting(shapeInfo);
    }
    // An owned array whose shape says "view" treats its own buffer as borrowed storage.
    LongType* owned = ShapeBuilders::copyShapeInfo(shapeInfo, true, nullptr);
    ArrayOptions::unsetPropertyBit(owned, ARRAY_IS_VIEW);
    auto result = shapeHelper.createFromExisting(owned);
    delete[] owned;
    return result;
  }

  LongType extras = ArrayOptions::extra(shapeInfo);
  extras = ArrayOptions::unsetPropertyBitForFlags(extras, ARRAY_IS_VIEW);
  extras = ArrayOptions::unsetPropertyBitForFlags(extras, ARRAY_HAS_PADDED_BUFFER);
  return shapeHelper.createShapeInfo(ArrayOptions::dataType(shapeInfo), shape::order(shapeInfo) == 'f' ? 'f' : 'c',
                                     static_cast<int>(shape::rank(shapeInfo)), shape::shapeOf(shapeInfo), extras);
}

ShapeList* ownedOutputShapeList(ShapeList* shapes) {
  if (shapes == nullptr) return nullptr;
  auto result = new ShapeList();
  for (int i = 0; i < shapes->size(); i++) {
    result->push_back(ownedOutputShapeInfo(shapes->at(i)));
  }
  delete shapes;
  return result;
}

}  // namespace ops
}  // namespace sd
