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
//  @author Adam Gibson
//

#include <system/op_boilerplate.h>

#if NOT_EXCLUDED(OP_where_np)

#include <helpers/ShapeUtils.h>
#include <ops/declarable/headers/boolean.h>

namespace sd {
namespace ops {

// Per-element mask over equal-shape condition/x/z. A scalar y replaces every
// masked element; an array y is consumed in logical order, one element per
// masked position. Every operand is addressed through its own shape and
// strides, and T is the operands' real storage type. Returns false when y has
// fewer elements than there are masked positions.
template <typename T>
static bool whereNpSameShape(NDArray* cond, NDArray* x, NDArray* y, NDArray* z) {
  const bool* c = cond->bufferAsT<bool>();
  const T* xb = x->bufferAsT<T>();
  const T* yb = y->bufferAsT<T>();
  T* zb = z->bufferAsT<T>();
  const bool scalarY = y->isScalar();
  const auto yLength = y->lengthOf();
  const auto rank = z->rankOf();
  const auto shape = z->shapeOf();
  const auto yRank = y->rankOf();
  const auto yShape = y->shapeOf();
  const auto yStrides = y->stridesOf();
  LongType numMatches = 0;
  for (LongType i = 0; i < z->lengthOf(); ++i) {
    LongType coords[SD_MAX_RANK] = {};
    LongType cOffset = 0, xOffset = 0, zOffset = 0;
    INDEX2COORDS(i, rank, shape, coords);
    COORDS2INDEX(rank, cond->stridesOf(), coords, cOffset);
    COORDS2INDEX(rank, x->stridesOf(), coords, xOffset);
    COORDS2INDEX(rank, z->stridesOf(), coords, zOffset);
    if (!c[cOffset]) {
      zb[zOffset] = xb[xOffset];
      continue;
    }
    if (scalarY) {
      zb[zOffset] = yb[0];
      continue;
    }
    if (numMatches >= yLength) return false;
    LongType yCoords[SD_MAX_RANK] = {};
    LongType yOffset = 0;
    INDEX2COORDS(numMatches, yRank, yShape, yCoords);
    COORDS2INDEX(yRank, yStrides, yCoords, yOffset);
    zb[zOffset] = yb[yOffset];
    ++numMatches;
  }
  return true;
}

CUSTOM_OP_IMPL(where_np, -1, 1, false, 0, 0) {
  auto condition = INPUT_VARIABLE(0);

  if (block.width() == 3) {
    auto x = INPUT_VARIABLE(1);
    auto y = INPUT_VARIABLE(2);

    auto z = OUTPUT_VARIABLE(0);
    // if cond matches x/y shape - we have per-element mask
    if (condition->isSameShape(x)) {
      REQUIRE_TRUE(x->isSameShape(z), 0, "Where: per-element mask needs an output of the condition's shape");
      REQUIRE_TRUE(x->dataType() == y->dataType() && z->dataType() == x->dataType(), 0,
                   "Where: x, y and output must share one data type, but got %s, %s and %s",
                   DataTypeUtils::asString(x->dataType()).c_str(), DataTypeUtils::asString(y->dataType()).c_str(),
                   DataTypeUtils::asString(z->dataType()).c_str());

      // Sync all inputs to host for direct buffer access, avoiding O(n^2) sync from per-element p()/e()
      condition->syncToHost();
      x->syncToHost();
      y->syncToHost();

      bool enoughValues = true;
      BUILD_SINGLE_SELECTOR(x->dataType(), enoughValues = whereNpSameShape, (condition, x, y, z),
                            SD_NUMERIC_TYPES);
      REQUIRE_TRUE(enoughValues, 0, "Where: y has fewer elements (%lld) than the condition has true values",
                   static_cast<long long>(y->lengthOf()));

      z->tickWriteHost();
      z->syncToDevice();
    } else {
      REQUIRE_TRUE(condition->lengthOf() == x->sizeAt(0), 0,
                   "Condition length should be equal to the dim0 of x/y to act as TAD-mask, but got %d instead",
                   condition->lengthOf());

      std::vector<LongType> idxs;
      idxs.push_back(0);
      auto dims = ShapeUtils::evalDimsToExclude(x->rankOf(), 1,idxs.data());
      auto tadsX = x->allTensorsAlongDimension(*dims);
      auto tadsY = y->allTensorsAlongDimension(*dims);
      auto tadsZ = z->allTensorsAlongDimension(*dims);

      for (int e = 0; e < tadsX.size(); e++) {
        if (!condition->e<bool>(e))
          tadsZ.at(e)->assign(tadsY.at(e));
        else
          tadsZ.at(e)->assign(tadsX.at(e));
      }

      delete dims;
    }
  } else {
    // in this case we return 2D matrix, which basically contains coordinates fo true

    REQUIRE_TRUE(block.width() == 1, 0, "Where op takes either 1 or 3 operands, But got %d operands instead",
                 block.width());
    LongType width = condition->rankOf();

    Where op;
    auto res(op.evaluate({condition}));
    REQUIRE_OK(res.status());
    NDArray* whereTrue = res.at(0);

    if (whereTrue->isEmpty()) return Status::OK;

    // Sync whereTrue to host for direct buffer access, avoiding O(n^2) sync from per-element p()/e()
    whereTrue->syncToHost();

    for (LongType outNext = 0; outNext < width; ++outNext) {
      auto output = OUTPUT_VARIABLE(outNext);
      auto outBuf = output->bufferAsT<LongType>();
      auto outLen = output->lengthOf();
      for (LongType e = 0; e < outLen; ++e) {
        // whereTrue is 2D [numTrue, rank], read element at (e, outNext)
        outBuf[e] = whereTrue->e<LongType>(e, outNext);
      }
      output->tickWriteHost();
      output->syncToDevice();
    }
  }

  return Status::OK;
}

DECLARE_SHAPE_FN(where_np) {
  auto shapes = SHAPELIST();
  if (block.width() == 3) {
    auto inShape = inputShape->at(1);
    shapes->push_back(CONSTANT(inShape));
  } else {
    auto condition = INPUT_VARIABLE(0);

    // Sync condition to host before accessing data via e<T>()
    condition->syncToHost();

    LongType numOfTrue = 0LL;  // condition->reduceNumber(reduce::CountNonZero).e<sd::LongType>(0);
    for (LongType i = 0; i < condition->lengthOf(); ++i)
      if (condition->e<bool>(i)) numOfTrue++;

    // Sync back to device so subsequent GPU kernels see current device buffer
    condition->syncToDevice();

    // output shape - a tuple of rank(inShape) 1D tensors with numOfTrue len
    if (numOfTrue) {
      for (LongType e = 0; e < condition->rankOf(); ++e) {
        shapes->push_back(ConstantShapeHelper::getInstance().vectorShapeInfo(numOfTrue, INT64));
      }
    } else {
      shapes->push_back(ConstantShapeHelper::getInstance().emptyShapeInfo(INT64));
    }
  }
  return shapes;
}

DECLARE_TYPES(where_np) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, BOOL)
      ->setAllowedInputTypes(1, ANY)
      ->setAllowedInputTypes(2, ANY)
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE);
}
}  // namespace ops
}  // namespace sd

#endif
