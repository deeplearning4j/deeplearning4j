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
#if NOT_EXCLUDED(OP_subtract)

#include <array/DataTypeUtils.h>
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/headers/broadcastable.h>
#include <ops/declarable/generic/helpers/BroadcastHelper.h>
#include <ops/declarable/helpers/broadcastableFused.h>

namespace sd {
namespace ops {
BROADCASTABLE_OP_IMPL(subtract, 0, 0) {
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
    // Ultra-fast path for packed row-major same-shape arrays
    const bool xContiguous = shape::isDenseRowMajor(x->shapeInfo());
    const bool yContiguous = shape::isDenseRowMajor(y->shapeInfo());
    const bool zContiguous = shape::isDenseRowMajor(z->shapeInfo());

    if (xContiguous && yContiguous && zContiguous) {
      helpers::fusedSubtractContiguous(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
#if !defined(SD_CUDA)
    if (zContiguous && x->rankOf() >= 2 && x->isSameShape(z) &&
        x->buffer() != z->buffer() && y->buffer() != z->buffer()) {
      helpers::fusedSubtractContiguous(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
#endif

    x->applyPairwiseTransform(pairwise::Subtract, y, z, nullptr);
    cleanupCasts();
    return Status::OK;
  }

  // Fast path: scalar or effectively-scalar (length 1) broadcast
  const auto xLen = x->lengthOf();
  const auto yLen = y->lengthOf();

  if (yLen == 1) {
    x->applyScalarArr(scalar::Subtract, y, z);
    cleanupCasts();
    return Status::OK;
  }
  if (xLen == 1) {
    // x - y where x is scalar: use ReverseSubtract
    y->applyScalarArr(scalar::ReverseSubtract, x, z);
    cleanupCasts();
    return Status::OK;
  }

  // Fast path: 1D-like array broadcast along last dimension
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
        helpers::fusedSubtract1DLast(*x, *y, *z);
        cleanupCasts();
        return Status::OK;
      }
      std::vector<sd::LongType> dims = {xRank - 1};
      if (yRank > 1) {
        std::vector<sd::LongType> yShape = {yLen};
        auto yReshaped = y->reshape(y->ordering(), yShape, false);
        x->applyBroadcast(broadcast::Subtract, &dims, yReshaped, z);
        delete yReshaped;
      } else {
        x->applyBroadcast(broadcast::Subtract, &dims, y, z);
      }
      cleanupCasts();
      return Status::OK;
    }
  }

  if (xRank == yRank && yRank >= 2 && x->isSameShape(z) && xLen > yLen && (xLen % yLen) == 0 &&
      shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo()) &&
      shape::isDenseRowMajor(z->shapeInfo())) {
    int split = 0;
    while (split < yRank && y->sizeAt(split) == 1) ++split;
    bool allTrailingMatch = (split > 0 && split < yRank);
    for (int i = split; allTrailingMatch && i < yRank; ++i) {
      if (y->sizeAt(i) != x->sizeAt(i)) allTrailingMatch = false;
    }
    if (allTrailingMatch) {
      helpers::fusedSubtract1DLast(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
  }

  if (xRank == yRank && xRank >= 2 && y->sizeAt(-1) == 1 && x->isSameShape(z) &&
      shape::isDenseRowMajor(z->shapeInfo()) &&
#if defined(SD_CUDA)
      shape::isDenseRowMajor(x->shapeInfo()) && shape::isDenseRowMajor(y->shapeInfo())
#else
      ((x->strideAt(-1) == 1 || x->sizeAt(-1) == 1) || (x->buffer() != z->buffer() && y->buffer() != z->buffer()))
#endif
  ) {
    bool leadingMatch = true;
    for (int i = 0; i < xRank - 1; ++i) {
      if (x->sizeAt(i) != y->sizeAt(i)) { leadingMatch = false; break; }
    }
    if (leadingMatch) {
      helpers::fusedSubtractRowBroadcast(*x, *y, *z);
      cleanupCasts();
      return Status::OK;
    }
  }

#if !defined(SD_CUDA)
  if (helpers::tryFusedSubtractBroadcastGeneral(*x, *y, *z)) {
    cleanupCasts();
    return Status::OK;
  }
#endif

  auto tZ = BroadcastHelper::broadcastApply(BroadcastOpsTuple::Subtract(), x, y, z);
  if (tZ == nullptr) {
    cleanupCasts();
    return Status::KERNEL_FAILURE;
  } else if (tZ != z) {
    OVERWRITE_RESULT(tZ);
  }

  cleanupCasts();
  return Status::OK;
}
DECLARE_SYN(Sub, subtract);
DECLARE_SYN(sub, subtract);

DECLARE_TYPES(subtract) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, INHERIT)
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING);
}

CUSTOM_OP_IMPL(subtract_bp, 3, 2, false, 0, 0) {
  auto x = INPUT_VARIABLE(0);
  auto y = INPUT_VARIABLE(1);
  auto epsNext = INPUT_VARIABLE(2);

  auto gradX = OUTPUT_VARIABLE(0);
  auto gradY = OUTPUT_VARIABLE(1);

  // transform::Neg is a SameOps transform (NDArray::applyTransform(transform::SameOps, ...)
  // throws unless target dtype == source dtype). subtractBpGradientType widens HALF/BFLOAT16
  // inputs to FLOAT32 outputs, so negating straight into gradY breaks whenever that widening
  // applies. Assign (which casts) into gradY, then negate in place at gradY's own dtype:
  // round-to-nearest is sign-symmetric, so -cast(v) == cast(-v) exactly, with no temporary.
  auto negateInto = [](NDArray* src, NDArray* dst) {
    if (src->dataType() == dst->dataType()) {
      src->applyTransform(transform::Neg, dst);
    } else {
      dst->assign(src);
      dst->applyTransform(transform::Neg, dst);
    }
  };

  if (x->isSameShape(y)) {
    // PWT case case
    negateInto(epsNext, gradY);
    gradX->assign(epsNext);
  } else if (y->isScalar()) {
    // scalar case
    auto reduce = epsNext->reduceNumber(reduce::Sum);
    auto tmp = -(*reduce);
    gradY->assign(&tmp);
    gradX->assign(epsNext);
    delete reduce;
  } else {
    // broadcastable
    auto axisX = ShapeUtils::evalBroadcastBackwardAxis(x->shapeInfo(), epsNext->shapeInfo());
    auto axisY = ShapeUtils::evalBroadcastBackwardAxis(y->shapeInfo(), epsNext->shapeInfo());

    if (axisX.size() > 0) {
      auto sum = epsNext->reduceAlongDimension(reduce::Sum, &axisX);
      gradX->assign(sum);
      delete sum;
    } else
      gradX->assign(epsNext);

    if (axisY.size() > 0) {
      auto sum = epsNext->reduceAlongDimension(reduce::Sum, &axisY);
      negateInto(sum, gradY);
      delete sum;
    } else {
      negateInto(epsNext, gradY);
    }
  }

  return Status::OK;
}

DECLARE_TYPES(subtract_bp) {
  // FP8 (ADR-0166): as add_bp, a custom op the broadcastable class rule does not reach.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_FLOATS})
      ->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
}

static DataType subtractBpGradientType(DataType xType, DataType yType, DataType epsType) {
  auto type = DataTypeUtils::pickPairwiseResultType(xType, yType);
  type = DataTypeUtils::pickPairwiseResultType(type, epsType);
  // Narrow float join -> FLOAT32 through the one accumulator authority (DataTypeUtils::
  // accumulatorType, ADR-0166); identical to the previous `isR(type) && type != DOUBLE &&
  // type != FLOAT32` rule for every float dtype. Non-float joins keep their own dtype
  // (accumulatorType would widen narrow integers, which this output dtype does not want).
  return DataTypeUtils::isR(type) ? DataTypeUtils::accumulatorType(type) : type;
}

DECLARE_SHAPE_FN(subtract_bp) {
  auto x = inputShape->at(0);
  auto y = inputShape->at(1);
  auto e = inputShape->at(2);

  auto gradType = subtractBpGradientType(ArrayOptions::dataType(x), ArrayOptions::dataType(y), ArrayOptions::dataType(e));
  auto gradXShape = ConstantShapeHelper::getInstance().createShapeInfo(gradType, const_cast<LongType*>(x));
  auto gradYShape = ConstantShapeHelper::getInstance().createShapeInfo(gradType, const_cast<LongType*>(y));
  return SHAPELIST(gradXShape, gradYShape);
}
}  // namespace ops
}  // namespace sd

#endif
