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
//  @author Yurii Shyrma (iuriish@yahoo.com)
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_multiply)

#include <array/DataTypeUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/broadcastableFused.h>

namespace sd {
namespace ops {

BROADCASTABLE_OP_IMPL(multiply, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto z = OUTPUT_VARIABLE(0);

  BROADCAST_CHECK_EMPTY(x, y, z);

  // When input types differ, cast to output type to avoid type-punning in kernels
  NDArray *castX = nullptr, *castY = nullptr;
  auto cleanupCasts = [&]() { delete castX; delete castY; };
  if (x->dataType() != z->dataType()) {
    castX = x->cast(z->dataType());
    x = castX;
  }
  if (y->dataType() != z->dataType()) {
    castY = y->cast(z->dataType());
    y = castY;
  }

  // Fast path: same shape - skip BroadcastHelper dispatch overhead
  if (x->isSameShape(y)) {
    const bool xContiguous = shape::isDenseRowMajor(x->shapeInfo());
    const bool yContiguous = shape::isDenseRowMajor(y->shapeInfo());
    const bool zContiguous = shape::isDenseRowMajor(z->shapeInfo());

    if (xContiguous && yContiguous && zContiguous) {
      helpers::fusedMultiplyContiguous(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
#if !defined(SD_CUDA)
    if (zContiguous && x->rankOf() >= 2 && x->isSameShape(z) &&
        ((x->sizeAt(-1) >= 8 && x->strideAt(-1) == 1 && y->strideAt(-1) == 1) ||
         (x->buffer() != z->buffer() && y->buffer() != z->buffer()))) {
      helpers::fusedMultiplyContiguous(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
#endif

    x->applyPairwiseTransform(pairwise::Multiply, y, z, nullptr);
    cleanupCasts();
    return Status::OK;
  }

  const auto xLen = x->lengthOf();
  const auto yLen = y->lengthOf();

  if (yLen == 1) {
    x->applyScalarArr(scalar::Multiply, y, z);
    cleanupCasts();
    return Status::OK;
  }
  if (xLen == 1) {
    y->applyScalarArr(scalar::Multiply, x, z);
    cleanupCasts();
    return Status::OK;
  }

  const auto xRank = x->rankOf();
  const auto yRank = y->rankOf();

  if (xRank > 1 && yLen == x->sizeAt(-1)) {
    bool compatible = true;
    for (int i = 0; i < yRank - 1; i++) {
      if (y->sizeAt(i) != 1) { compatible = false; break; }
    }
    if (compatible && (yRank == 1 || y->sizeAt(-1) == x->sizeAt(-1))) {
      if (shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
          shape::isDenseRowMajor(z->shapeInfo())) {
        helpers::fusedMultiply1DLast(*x, *y, *z);
        cleanupCasts();
        return Status::OK;
      }
#if !defined(SD_CUDA)
      if (helpers::tryFusedMultiplyBroadcastGeneral(*x, *y, *z)) {
        cleanupCasts();
        return Status::OK;
      }
#endif

      std::vector<sd::LongType> dims = {xRank - 1};
      // applyBroadcast expects the other array to match TAD shape exactly,
      // so reshape y to strip leading 1s when yRank > 1.
      // Use view (copyToNewBuff=false) to avoid buffer allocation/deallocation
      // which breaks CUDA graph capture (cudaFreeAsync on default stream).
      if (yRank > 1) {
        std::vector<sd::LongType> yShape = {yLen};
        auto yReshaped = y->reshape(y->ordering(), yShape, false);
        x->applyBroadcast(broadcast::Multiply, &dims, yReshaped, z);
        delete yReshaped;
      } else {
        x->applyBroadcast(broadcast::Multiply, &dims, y, z);
      }
      cleanupCasts();
      return Status::OK;
    }
  }
  if (yRank > 1 && xLen == y->sizeAt(-1)) {
    bool compatible = true;
    for (int i = 0; i < xRank - 1; i++) {
      if (x->sizeAt(i) != 1) { compatible = false; break; }
    }
    if (compatible && (xRank == 1 || x->sizeAt(-1) == y->sizeAt(-1))) {
      if (shape::isDenseRowMajor(y->shapeInfo()) && shape::isDenseRowMajor(x->shapeInfo()) &&
          shape::isDenseRowMajor(z->shapeInfo())) {
        helpers::fusedMultiply1DLast(*y, *x, *z);
        cleanupCasts();
        return Status::OK;
      }

      std::vector<sd::LongType> dims = {yRank - 1};
      if (xRank > 1) {
        std::vector<sd::LongType> xShape = {xLen};
        auto xReshaped = x->reshape(x->ordering(), xShape, false);
        y->applyBroadcast(broadcast::Multiply, &dims, xReshaped, z);
        delete xReshaped;
      } else {
        y->applyBroadcast(broadcast::Multiply, &dims, x, z);
      }
      cleanupCasts();
      return Status::OK;
    }
  }

  if (xRank == yRank && yRank >= 2 && x->isSameShape(z) && xLen > yLen && (xLen % yLen) == 0) {
    int split = 0;
    while (split < yRank && y->sizeAt(split) == 1) ++split;
    bool allTrailingMatch = (split > 0 && split < yRank);
    for (int i = split; allTrailingMatch && i < yRank; ++i) {
      if (y->sizeAt(i) != x->sizeAt(i)) allTrailingMatch = false;
    }
    if (allTrailingMatch) {
      if (shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
          shape::isDenseRowMajor(z->shapeInfo())) {
        helpers::fusedMultiply1DLast(*x, *y, *z);
        cleanupCasts();
        return Status::OK;
      }
#if !defined(SD_CUDA)
      if (helpers::tryFusedMultiplyBroadcastGeneral(*x, *y, *z)) {
        cleanupCasts();
        return Status::OK;
      }
#endif
      std::vector<sd::LongType> dims;
      std::vector<sd::LongType> yShape;
      for (int i = split; i < xRank; i++) {
        dims.push_back(i);
        yShape.push_back(y->sizeAt(i));
      }
      auto yReshaped = y->reshape(y->ordering(), yShape, false);
      x->applyBroadcast(broadcast::Multiply, &dims, yReshaped, z);
      delete yReshaped;
      cleanupCasts();
      return Status::OK;
    }
  }

  if (xRank == yRank && xRank >= 2 && y->isSameShape(z) && yLen > xLen && (yLen % xLen) == 0) {
    int split = 0;
    while (split < xRank && x->sizeAt(split) == 1) ++split;
    bool allTrailingMatch = (split > 0 && split < xRank);
    for (int i = split; allTrailingMatch && i < xRank; ++i) {
      if (x->sizeAt(i) != y->sizeAt(i)) allTrailingMatch = false;
    }
    if (allTrailingMatch) {
      if (shape::isDenseRowMajor(y->shapeInfo()) && shape::isDenseRowMajor(x->shapeInfo()) &&
          shape::isDenseRowMajor(z->shapeInfo())) {
        helpers::fusedMultiply1DLast(*y, *x, *z);
        cleanupCasts();
        return Status::OK;
      }
      std::vector<sd::LongType> dims;
      std::vector<sd::LongType> xShape;
      for (int i = split; i < yRank; i++) {
        dims.push_back(i);
        xShape.push_back(x->sizeAt(i));
      }
      auto xReshaped = x->reshape(x->ordering(), xShape, false);
      y->applyBroadcast(broadcast::Multiply, &dims, xReshaped, z);
      delete xReshaped;
      cleanupCasts();
      return Status::OK;
    }
  }

  if (xRank == yRank && xRank >= 2 && shape::isDenseRowMajor(z->shapeInfo())) {
    if (y->sizeAt(-1) == 1 && x->isSameShape(z) &&
#if defined(SD_CUDA)
        shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())
#else
        (x->strideAt(-1) == 1 || x->sizeAt(-1) == 1)
#endif
    ) {
      bool leadingMatch = true;
      for (int i = 0; i < xRank - 1; ++i) {
        if (x->sizeAt(i) != y->sizeAt(i)) { leadingMatch = false; break; }
      }
      if (leadingMatch) {
        helpers::fusedMultiplyRowBroadcast(*x, *y, *z);
        cleanupCasts();
        return Status::OK;
      }
    } else if (x->sizeAt(-1) == 1 && y->isSameShape(z) &&
#if defined(SD_CUDA)
               shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())
#else
               (y->strideAt(-1) == 1 || y->sizeAt(-1) == 1)
#endif
    ) {
      bool leadingMatch = true;
      for (int i = 0; i < yRank - 1; ++i) {
        if (y->sizeAt(i) != x->sizeAt(i)) { leadingMatch = false; break; }
      }
      if (leadingMatch) {
        helpers::fusedMultiplyRowBroadcast(*y, *x, *z);
        cleanupCasts();
        return Status::OK;
      }
    }
  }

#if !defined(SD_CUDA)
  if (helpers::tryFusedMultiplyBroadcastGeneral(*x, *y, *z)) {
    cleanupCasts();
    return Status::OK;
  }
#endif

  auto tZ = BroadcastHelper::broadcastApply(BroadcastOpsTuple::Multiply(), x, y, z);
  if (tZ == nullptr) {
    cleanupCasts();
    return Status::KERNEL_FAILURE;
  } else if (tZ != z)
    THROW_EXCEPTION("multiply: result was replaced");

  cleanupCasts();
  return Status::OK;
}
DECLARE_SYN(Mul, multiply);

DECLARE_TYPES(multiply) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

DECLARE_TYPES(multiply_bp) {
  // FP8 (ADR-0166): as add_bp, a custom op the broadcastable class rule does not reach.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

static DataType multiplyBpGradientType(DataType xType, DataType yType, DataType dLdzType) {
  auto type = DataTypeUtils::pickPairwiseResultType(xType, yType);
  type = DataTypeUtils::pickPairwiseResultType(type, dLdzType);
  // Narrow float join -> FLOAT32 through the one accumulator authority (DataTypeUtils::
  // accumulatorType, ADR-0166); identical to the previous `isR(type) && type != DOUBLE &&
  // type != FLOAT32` rule for every float dtype. Non-float joins keep their own dtype
  // (accumulatorType would widen narrow integers, which this output dtype does not want).
  return DataTypeUtils::isR(type) ? DataTypeUtils::accumulatorType(type) : type;
}

///////////////////////////////////////////////////////////////////
CUSTOM_OP_IMPL(multiply_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto dLdz = INPUT_VARIABLE(2);

  auto dLdx = OUTPUT_VARIABLE(0);
  auto dLdy = OUTPUT_VARIABLE(1);

  NDArray *xCastForDLdy = nullptr, *yCastForDLdx = nullptr;
  NDArray *dLdzCastForDLdx = nullptr, *dLdzCastForDLdy = nullptr;
  NDArray* xForDLdy = x;
  NDArray* yForDLdx = y;
  NDArray* dLdzForDLdx = dLdz;
  NDArray* dLdzForDLdy = dLdz;
  if (x->dataType() != dLdy->dataType()) {
    xCastForDLdy = x->cast(dLdy->dataType());
    xForDLdy = xCastForDLdy;
  }
  if (y->dataType() != dLdx->dataType()) {
    yCastForDLdx = y->cast(dLdx->dataType());
    yForDLdx = yCastForDLdx;
  }
  if (dLdz->dataType() != dLdx->dataType()) {
    dLdzCastForDLdx = dLdz->cast(dLdx->dataType());
    dLdzForDLdx = dLdzCastForDLdx;
  }
  if (dLdz->dataType() != dLdy->dataType()) {
    dLdzCastForDLdy = dLdz->cast(dLdy->dataType());
    dLdzForDLdy = dLdzCastForDLdy;
  }
  auto cleanupBpCasts = [&]() {
    delete xCastForDLdy;
    delete yCastForDLdx;
    delete dLdzCastForDLdx;
    delete dLdzCastForDLdy;
  };

   LongType* dLdzShapeInfo = nullptr;
  const bool areShapesBroadcastable =
      ShapeUtils::evalBroadcastShapeInfo(x->shapeInfo(), y->shapeInfo(), true, dLdzShapeInfo, block.getWorkspace());
  REQUIRE_TRUE(areShapesBroadcastable, 0,
               "MULTIPLY_BP OP: the shapes of x %s and y %s are not suitable for broadcast !",
               ShapeUtils::shapeAsString(x).c_str(), ShapeUtils::shapeAsString(y).c_str());


  const LongType xLen = x->lengthOf();
  const LongType yLen = y->lengthOf();

  if (x->isScalar() && y->isScalar()) {  // both are scalars
    yForDLdx->applyPairwiseTransform(pairwise::Multiply, dLdzForDLdx, dLdx);
    xForDLdy->applyPairwiseTransform(pairwise::Multiply, dLdzForDLdy, dLdy);

  } else if (x->isScalar()) {  // x is scalar and y is not
    NDArray *yMulDldz = (*yForDLdx) * (*dLdzForDLdx);
    NDArray *dLdxTemp = yMulDldz->reduceNumber(reduce::Sum);
    dLdx->assign(dLdxTemp);
    delete yMulDldz;
    delete dLdxTemp;
    dLdzForDLdy->applyScalarArr(scalar::Multiply, xForDLdy, dLdy);
  } else if (y->isScalar()) {  // y is scalar and x is not
    NDArray *xMulDldz = (*xForDLdy) * (*dLdzForDLdy);
    NDArray *dLdyTemp = xMulDldz->reduceNumber(reduce::Sum);
    dLdy->assign(dLdyTemp);
    delete xMulDldz;
    delete dLdyTemp;
    dLdzForDLdx->applyScalarArr(scalar::Multiply, yForDLdx, dLdx);
  } else if (x->isSameShape(y)) {
    xForDLdy->applyPairwiseTransform(pairwise::Multiply, dLdzForDLdy, dLdy);
    yForDLdx->applyPairwiseTransform(pairwise::Multiply, dLdzForDLdx, dLdx);
  } else if (x->isSameShape(dLdz)) {
    // Allocate a fresh buffer — NDArray(other, copyStrides, ctx) shares the raw data pointer
    // with `other`, so tiling into it would corrupt dLdz.
    std::vector<LongType> tileShape(dLdz->shapeOf(), dLdz->shapeOf() + dLdz->rankOf());
    NDArray yTiled(dLdz->ordering(), tileShape, dLdx->dataType(), block.launchContext());
    yForDLdx->tile(yTiled);
    std::vector<LongType> axesForY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), dLdz->shapeInfo());

    NDArray *xMulDldz = (*xForDLdy) * (*dLdzForDLdy);
    NDArray *dLdyTemp = xMulDldz->reduceAlongDimension(reduce::Sum, &axesForY);
    dLdy->assign(dLdyTemp);
    delete xMulDldz;
    delete dLdyTemp;
    yTiled.applyPairwiseTransform(pairwise::Multiply, dLdzForDLdx, dLdx);
  } else if (y->isSameShape(dLdz)) {
    // Allocate a fresh buffer — NDArray(other, copyStrides, ctx) shares the raw data pointer
    // with `other`, so tiling into it would corrupt dLdz.
    std::vector<LongType> tileShape(dLdz->shapeOf(), dLdz->shapeOf() + dLdz->rankOf());
    NDArray xTiled(dLdz->ordering(), tileShape, dLdy->dataType(), block.launchContext());
    xForDLdy->tile(xTiled);
    std::vector<LongType> axesForX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), dLdz->shapeInfo());
    NDArray *yMulDldz = (*yForDLdx) * (*dLdzForDLdx);
    NDArray *dLdxTemp = yMulDldz->reduceAlongDimension(reduce::Sum, &axesForX);
    dLdx->assign(dLdxTemp);
    delete yMulDldz;
    delete dLdxTemp;
    xTiled.applyPairwiseTransform(pairwise::Multiply, dLdzForDLdy, dLdy);
  } else {
    std::vector<LongType> axesForX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), dLdz->shapeInfo());
    std::vector<LongType> axesForY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), dLdz->shapeInfo());

    // For dLdx
    NDArray *yMulDldz = (*yForDLdx) * (*dLdzForDLdx);
    NDArray *dLdxTemp = yMulDldz->reduceAlongDimension(reduce::Sum, &axesForX);
    dLdx->assign(dLdxTemp);
    delete yMulDldz;
    delete dLdxTemp;

    // For dLdy
    NDArray *xMulDldz = (*xForDLdy) * (*dLdzForDLdy);
    NDArray *dLdyTemp = xMulDldz->reduceAlongDimension(reduce::Sum, &axesForY);
    dLdy->assign(dLdyTemp);
    delete xMulDldz;
    delete dLdyTemp;
  }

  cleanupBpCasts();
  return Status::OK;
}

DECLARE_SHAPE_FN(multiply_bp) {
  auto xShapeInfo = inputShape->at(0);
  auto yShapeInfo = inputShape->at(1);
  auto dLdzShapeInfo = inputShape->at(2);
  auto gradType = multiplyBpGradientType(ArrayOptions::dataType(xShapeInfo), ArrayOptions::dataType(yShapeInfo),
                                         ArrayOptions::dataType(dLdzShapeInfo));
  auto dLdxShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(gradType, const_cast<LongType*>(xShapeInfo));
  auto dLdyShapeInfo = ConstantShapeHelper::getInstance().createShapeInfo(gradType, const_cast<LongType*>(yShapeInfo));
  return SHAPELIST(dLdxShapeInfo, dLdyShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
