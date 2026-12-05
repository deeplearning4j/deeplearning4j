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
// Created by raver119 on 16.10.2017.
//
#include <array/DataTypeUtils.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/ShapeUtils.h>
#include <graph/LegacyOpTypeCodes.h>

#include <ops/declarable/LegacyReduceLongOp.h>

#include <ops/declarable/OpRegistrator.h>
#include <legacy/NativeOpExecutioner.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
LegacyReduceLongOp::LegacyReduceLongOp() : LegacyOp(1) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyReduceLongOp::LegacyReduceLongOp(int opNum) : LegacyOp(1, opNum) {
  this->getOpDescriptor()->addTraits(
      OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE);
  // Shape fn reads INPUT_VARIABLE(1) (axes) values when wired (block.width() > 1);
  // natural numInputs gating excludes it for the width==1 (iArgs-only) invocation.
  this->getOpDescriptor()->setShapeValueInputs({1});
}

LegacyOp* LegacyReduceLongOp::clone() { return new LegacyReduceLongOp(this->_opNum); }

// See LegacyReduceSameOp::emptyHandling() for the rationale: the dispatched
// kernels (loops/{cpu,cuda}/reduce/reduce_long.{hpp,cu}) already guard every
// empty-input case (identity write when z is non-empty, no-op when z is also
// empty), so the default EMPTY_SKIP would only make a full (no-axis) reduction's
// scalar output -- which is never empty -- keep stale data instead of the
// correct identity (e.g. countNonZero(empty) -> 0).
samediff::EmptyHandling LegacyReduceLongOp::emptyHandling() {
  return samediff::EmptyHandling::EMPTY_EXECUTE;
}

void LegacyReduceLongOp::registerTypes() {
  // Reduce-long ops (countNonZero, countZero, matchConditionCount) produce
  // INT64 output regardless of input type — NOT same mode.
  this->getOpDescriptor()->setSameMode(false);
  this->getOpDescriptor()->setAllowedOutputTypes({INT64});
  this->getOpDescriptor()->setAllowedInputTypes(ANY);
}

Status LegacyReduceLongOp::validateAndExecute(Context& block) {
  auto x = INPUT_VARIABLE(0);

  auto z = OUTPUT_VARIABLE(0);

  NDArray::prepareSpecialUse({z}, {x});

  int opNum = block.opNum() < 0 ? this->_opNum : block.opNum();
  sd_debug("Executing LegacyReduceFloatOp: [%i]\n", opNum);

  auto axis = *block.getAxis();
  bool allAxes = false;

  ExtraArguments extras(*block.getTArguments());
  PointersManager manager(block.launchContext(), "LegacyReduceLongOp");

  if (block.width() == 1) {
    if (axis.size() == static_cast<size_t>(x->rankOf())) allAxes = true;

    if ((axis.empty()) || (axis.size() == 1 && axis[0] == DataTypeUtils::max<int>()) || allAxes) {
      // scalar
      NativeOpExecutioner::execReduceLongScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_REDUCE_LONG, opNum, x->dataType())), sd::LegacyTensorArg::fromArray(z));
    } else {
      // TAD
      std::vector<LongType> dims(axis);

      for (size_t e = 0; e < dims.size(); e++)
        if (dims[e] < 0) dims[e] += x->rankOf();

      if (dims.size() > 1) std::sort(dims.begin(), dims.end());

      REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions required for reduction!");

      const LongType* zShapeInfoH = z->shapeInfo();
      const LongType* zShapeInfoD = z->specialShapeInfo();

      if (x->rankOf() - dims.size() != static_cast<size_t>(z->rankOf())) {
        auto zPack = ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(
            z->shapeInfo(), &dims, z->getContext()->getWorkspace());
        zShapeInfoH = reinterpret_cast<LongType const*>(zPack->primary());
        zShapeInfoD = reinterpret_cast<LongType const*>(zPack->special());
      }

      // Vulkan consumes semantic axes; CPU/CUDA consume the legacy full-rank permutation.
#if defined(SD_VULKAN)
      auto* dims2 = new std::vector<LongType>(dims);
#else
      auto* dims2 = ShapeUtils::evalDimsForReduceOp(x->rankOf(), &dims);
#endif
      NativeOpExecutioner::execReduceLong(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_REDUCE_LONG, opNum, x->dataType())),
                                          sd::LegacyTensorArg::withShape(z, zShapeInfoH, zShapeInfoD), dims2->data(), dims2->size());

      delete dims2;

    }

    STORE_RESULT(*z);
  } else {
    auto indices = INPUT_VARIABLE(1);

    // TF/ONNX noop_with_empty_axes identity: a wired axes input that is
    // genuinely empty means "no axes to reduce over" -> return the input
    // unchanged, computed by this op's OWN kernel rather than a dtype cast.
    // z was already allocated with x's exact shape (dense) and forced
    // INT64 dtype by the calculateOutputShape identity branch above. Do NOT
    // fall through to the allAxes/TAD logic below: that treats an empty
    // indices vector as "reduce all" (D7), which is the deliberately
    // different contract for the width == 1 case (no axis input wired at
    // all).
    //
    // A straight cast (z->assign(x)) is WRONG here: countNonZero(2.5) must
    // be 1 (one nonzero element), not truncate-cast(2.5) == 2; countZero(0.0)
    // must be 1 (the element IS zero), not cast(0.0) == 0; matchConditionCount
    // needs its T-arg condition applied per element, which a cast ignores
    // entirely. Reusing the op's own update()/postProcess() (with the same
    // extraParams used by the TAD branch below) over a synthetic trailing
    // unit axis (TAD length 1) gives the exact result a genuine singleton
    // reduction would, uniformly for every reduce-long op.
    if (indices->lengthOf() == 0) {
      std::vector<LongType> viewShape(x->shapeOf(), x->shapeOf() + x->rankOf());
      viewShape.push_back(1);
      NDArray* xView = x->reshape(x->ordering(), viewShape, false);
      std::vector<LongType> unitDims = {x->rankOf()};
      std::vector<LongType>* dims2 = ShapeUtils::evalDimsForReduceOp(xView->rankOf(), &unitDims);
      NativeOpExecutioner::execReduceLong(block.launchContext(), opNum, xView->buffer(), xView->shapeInfo(),
                                          xView->specialBuffer(), xView->specialShapeInfo(),
                                          extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_REDUCE_LONG, opNum, x->dataType())), z->buffer(), z->shapeInfo(),
                                          z->specialBuffer(), z->specialShapeInfo(), dims2->data(), dims2->size());
      delete dims2;
      delete xView;
    } else {
    if (indices->lengthOf() == x->rankOf()) allAxes = true;


    std::vector<LongType> dims(indices->lengthOf());
    for (int e = 0; e < indices->lengthOf(); e++) {
      // segfault on macOS if not like this
      int f = indices->e<int>(e);
      dims[e] = f >= 0 ? f : f += x->rankOf();
    }

    if ((block.getIArguments()->size() == 1 && INT_ARG(0) == DataTypeUtils::max<int>()) || allAxes) {
      // scalar
      NativeOpExecutioner::execReduceLongScalar(
          block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x),
          extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_REDUCE_LONG, opNum, x->dataType())), sd::LegacyTensorArg::fromArray(z));
    } else {
      // TAD
      REQUIRE_TRUE(dims.size() > 0, 0, "Some dimensions required for reduction!");

      const LongType* zShapeInfoH = z->shapeInfo();
      const LongType* zShapeInfoD = z->specialShapeInfo();

      if (x->rankOf() - dims.size() != static_cast<size_t>(z->rankOf())) {
        auto zPack = ConstantShapeHelper::getInstance().createShapeInfoWithNoUnitiesForReduce(
            z->shapeInfo(), &dims, z->getContext()->getWorkspace());
        zShapeInfoH = reinterpret_cast<LongType const*>(zPack->primary());
        zShapeInfoD = reinterpret_cast<LongType const*>(zPack->special());
      }

      // Vulkan consumes semantic axes; CPU/CUDA consume the legacy full-rank permutation.
#if defined(SD_VULKAN)
      auto* dims2 = new std::vector<LongType>(dims);
#else
      auto* dims2 = ShapeUtils::evalDimsForReduceOp(x->rankOf(), &dims);
#endif
      NativeOpExecutioner::execReduceLong(block.launchContext(), opNum, sd::LegacyTensorArg::fromArray(x), extras.argumentsAsT(graph::legacyParamStorage(graph::LEGACY_REDUCE_LONG, opNum, x->dataType())),
                                          sd::LegacyTensorArg::withShape(z, zShapeInfoH, zShapeInfoD), dims2->data(), dims2->size());
      delete  dims2;

    }
    }
  }

  NDArray::registerSpecialUse({z}, {x});

  traceExecIfNeeded(block);


  return Status::OK;
}

/**
 *   For all reductions rules are simple: either you return scalar, or you return reduced NDArray.
 *   It solely depends on input shape, and requested dimensions
 */
ShapeList* LegacyReduceLongOp::calculateOutputShape(ShapeList* inputShape, Context& block) {
  auto inShape = inputShape->at(0);

  LongType* newShape;

  // A wired (width > 1) axes input that is genuinely empty means TF/ONNX
  // noop_with_empty_axes identity: return the input's shape unchanged, not a
  // reduction. This must stay in lockstep with
  // InferenceSession.handleReduceOpAxis/executeStandardOp (the eager Java
  // path). DTYPE, however, is NOT preserved from the input: this op family
  // (countNonZero/countZero/matchConditionCount) ALWAYS declares INT64
  // output (registerTypes() below, and BaseReduceLongOp.calculateOutputDataTypes()
  // on the Java side) regardless of input dtype -- including in the normal,
  // non-identity reduction branch just below, which forces INT64 via
  // evalReduceShapeInfo's explicit-dtype overload. Preserving the raw input
  // dtype here instead would make this one identity case the only path in
  // the whole op where the SDVariable's actual runtime dtype disagrees with
  // its own statically-declared dtype. A compile-time-only empty axis
  // (width == 1, no axis input wired at all) is a different case -- "no
  // axis argument was given" -- and must still reduce all dimensions per D7
  // / evalReduceShapeInfo's own "empty dimsToExclude == reduce all"
  // contract.
  //
  // The output shape is built FRESH via ShapeBuilders::createShapeInfo
  // (dims + order only) rather than copying inShape's strides via
  // copyShapeInfoWithNewType. If x is a non-dense view (permuted, F-order,
  // or a stepped/offset slice), its strides can require addressing past
  // shape::length(inShape) elements -- e.g. a stride-2 view of 10 elements
  // reaches element index 18, but a freshly allocated 10-element output
  // buffer only has valid indices 0-9. createShapeInfo recomputes dense
  // strides via shape::updateStrides, so the output's packing never depends
  // on how x happens to be laid out.
  if (block.width() > 1 && INPUT_VARIABLE(1)->lengthOf() == 0) {
    auto longShape = ShapeBuilders::createShapeInfo(DataType::INT64, shape::order(inShape), shape::rank(inShape),
                                                     shape::shapeOf(inShape), block.workspace(), false);
    auto result = CONSTANT(longShape);
    delete[] longShape;
    return SHAPELIST(result);
  }


  auto keepDims = block.numB() > 0 ? B_ARG(0) : false;
  auto newFormat = block.numB() > 1 ? B_ARG(1) : true;

  auto axis = block.width() > 1 ? INPUT_VARIABLE(1)->asVectorT<LongType>() : *block.getAxis();


  // in this case we're building proper shape for reduction
  return SHAPELIST(ShapeUtils::evalReduceShapeInfo(shape::order(inShape), &axis, inShape, DataType::INT64, keepDims,
                                                   !newFormat, block.workspace()));
}
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
