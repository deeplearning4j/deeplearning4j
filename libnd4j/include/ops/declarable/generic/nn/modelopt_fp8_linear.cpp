/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_modelopt_fp8_linear)
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <helpers/ConstantShapeHelper.h>
#include <cstdint>

namespace sd {
namespace ops {

// Distinct DataBuffer wrappers can still cover overlapping external storage.
static bool modelOptFp8StorageAliases(NDArray* a, NDArray* b) {
  auto* ab = a->dataBuffer();
  auto* bb = b->dataBuffer();
  if (a == b) return true;
  if (!ab || !bb) return false;
  if (ab == bb) return true;
  auto overlaps = [](void* p, size_t pn, void* q, size_t qn) {
    if (!p || !q || !pn || !qn) return false;
    const auto x = reinterpret_cast<uintptr_t>(p), y = reinterpret_cast<uintptr_t>(q);
    return x <= y ? y - x < pn : x - y < qn;
  };
  return overlaps(ab->primary(), ab->getLenInBytes(), bb->primary(), bb->getLenInBytes()) ||
         overlaps(ab->special(), ab->getLenInBytes(), bb->special(), bb->getLenInBytes());
}

CUSTOM_OP_IMPL(modelopt_fp8_linear, 3, 1, false, 0, 1) {
  using Format = helpers::ModelOptFp8;
  const bool weightOnly = (block.width() == 3);
  REQUIRE_TRUE(block.width() == 3 || block.width() == 4, 0,
               "modelopt_fp8_linear: expected 4 inputs (W8A8) or 3 inputs with weightOnly IArg=1");
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto weightScale = INPUT_VARIABLE(2);
  auto inputScale = weightOnly ? nullptr : INPUT_VARIABLE(3);
  auto z = OUTPUT_VARIABLE(0);
  if (weightOnly) {
    REQUIRE_TRUE(block.numI() == 2 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
                 (INT_ARG(0) == 0 || INT_ARG(0) == 1) && INT_ARG(1) == 1, 0,
                 "modelopt_fp8_linear: 3-input weight-only mode requires IArgs {floatOutput(0|1), 1} and at most one DArg");
  } else {
    REQUIRE_TRUE(block.numI() == 1 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
                 (INT_ARG(0) == 0 || INT_ARG(0) == 1), 0,
                 "modelopt_fp8_linear: floatOutput must be 0 or 1 (one IArg, at most one DArg)");
  }
  REQUIRE_TRUE(x->rankOf() >= 1 && w->rankOf() == 2, 0,
               "modelopt_fp8_linear: expected X[...,K] and W[N,K]");
  REQUIRE_TRUE(w->sizeAt(1) == x->sizeAt(-1), 0, "modelopt_fp8_linear: K dimensions differ");
  if (weightOnly) {
    REQUIRE_TRUE(helpers::modelOptFp8WeightOnlyScaleShapeValid(weightScale->shapeInfo(), w->sizeAt(0)), 0,
                 "modelopt_fp8_linear: weight-only weightScale must be scalar, [1], [1,1], [N], or [N,1]");
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(x->dataType()) &&
                 w->dataType() == DataTypeUtils::fromT<Format::Storage>() &&
                 weightScale->dataType() == DataTypeUtils::fromT<Format::ScaleStorage>(), 0,
                 "modelopt_fp8_linear: invalid input dtypes");
  } else {
    REQUIRE_TRUE(weightScale->rankOf() == 0 && inputScale->rankOf() == 0 &&
                 weightScale->lengthOf() == 1 && inputScale->lengthOf() == 1, 0,
                 "modelopt_fp8_linear: scales must be nonempty scalars");
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(x->dataType()) &&
                 w->dataType() == DataTypeUtils::fromT<Format::Storage>() &&
                 weightScale->dataType() == DataTypeUtils::fromT<Format::ScaleStorage>() &&
                 inputScale->dataType() == DataTypeUtils::fromT<Format::Scale>(), 0,
                 "modelopt_fp8_linear: invalid input dtypes");
  }
  DataType expectedOut = INT_ARG(0) ? FLOAT32 : x->dataType();
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(requested), 0,
                 "modelopt_fp8_linear: DArg output dtype is not an admitted numeric type");
    REQUIRE_TRUE(INT_ARG(0) == 0 || requested == FLOAT32, 0,
                 "modelopt_fp8_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    expectedOut = requested;
  }
  REQUIRE_TRUE(z->dataType() == expectedOut && z->rankOf() == x->rankOf() &&
               z->sizeAt(-1) == w->sizeAt(0), 0, "modelopt_fp8_linear: incorrect output shape or dtype");
  for (int d = 0; d < x->rankOf() - 1; ++d)
    REQUIRE_TRUE(z->sizeAt(d) == x->sizeAt(d), 0, "modelopt_fp8_linear: output leading dimensions differ");
  for (auto input : {x, w, weightScale, inputScale})
    if (input != nullptr)
      REQUIRE_TRUE(!modelOptFp8StorageAliases(z, input), 0,
                   "modelopt_fp8_linear: output must not alias an input");
  if (weightOnly) {
    helpers::modelOptLinear<helpers::ModelOptFp8WeightOnly>(block.launchContext(), x, w, weightScale, nullptr, z);
  } else {
    helpers::modelOptLinear<Format>(block.launchContext(), x, w, weightScale, inputScale, z);
  }
  return Status::OK;
}

DECLARE_TYPES(modelopt_fp8_linear) {
  using Format = helpers::ModelOptFp8;
  // X and Y (same-type, floatOutput=1 -> FLOAT32, or D_ARG(0)): every numeric type, FP8 included
  // (modelOptActivationTypeAdmitted); FP32 compute (FP64 for DOUBLE), sd_cast store.
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2})
      ->setAllowedInputTypes(1, {DataTypeUtils::fromT<Format::Storage>()})
      ->setAllowedInputTypes(2, {DataTypeUtils::fromT<Format::ScaleStorage>()})
      ->setAllowedInputTypes(3, {DataTypeUtils::fromT<Format::Scale>()})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2})
      ->setShapeValueInputs({})->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(modelopt_fp8_linear) {
  using Format = helpers::ModelOptFp8;
  const bool weightOnly = (inputShape->size() == 3);
  REQUIRE_TRUE(inputShape->size() == 3 || inputShape->size() == 4, 0,
               "modelopt_fp8_linear: expected 4 inputs (W8A8) or 3 inputs with weightOnly IArg=1");
  if (weightOnly) {
    REQUIRE_TRUE(block.numI() == 2 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
                 (INT_ARG(0) == 0 || INT_ARG(0) == 1) && INT_ARG(1) == 1, 0,
                 "modelopt_fp8_linear: 3-input weight-only mode requires IArgs {floatOutput(0|1), 1} and at most one DArg");
  } else {
    REQUIRE_TRUE(block.numI() == 1 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
                 (INT_ARG(0) == 0 || INT_ARG(0) == 1), 0,
                 "modelopt_fp8_linear: floatOutput must be 0 or 1 (one IArg, at most one DArg)");
  }
  auto x = inputShape->at(0);
  auto w = inputShape->at(1);
  auto ws = inputShape->at(2);
  const int rank = shape::rank(x);
  if (weightOnly) {
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(ArrayOptions::dataType(x)) &&
                 ArrayOptions::dataType(w) == DataTypeUtils::fromT<Format::Storage>() &&
                 ArrayOptions::dataType(ws) == DataTypeUtils::fromT<Format::ScaleStorage>(), 0,
                 "modelopt_fp8_linear: invalid input dtypes");
    REQUIRE_TRUE(rank >= 1 && shape::rank(w) == 2 &&
                 helpers::modelOptFp8WeightOnlyScaleShapeValid(ws, shape::sizeAt(w, 0)), 0,
                 "modelopt_fp8_linear: incorrect input ranks");
  } else {
    auto xs = inputShape->at(3);
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(ArrayOptions::dataType(x)) &&
                 ArrayOptions::dataType(w) == DataTypeUtils::fromT<Format::Storage>() &&
                 ArrayOptions::dataType(ws) == DataTypeUtils::fromT<Format::ScaleStorage>() &&
                 ArrayOptions::dataType(xs) == DataTypeUtils::fromT<Format::Scale>(), 0,
                 "modelopt_fp8_linear: invalid input dtypes");
    REQUIRE_TRUE(rank >= 1 && shape::rank(w) == 2 && shape::rank(ws) == 0 && shape::rank(xs) == 0 &&
                 !shape::isEmptyConst(ws) && !shape::isEmptyConst(xs), 0,
                 "modelopt_fp8_linear: incorrect input ranks");
  }
  REQUIRE_TRUE(shape::sizeAt(w, 1) == shape::sizeAt(x, rank - 1), 0,
               "modelopt_fp8_linear: K dimensions differ");
  std::vector<LongType> dims(shape::shapeOf(x), shape::shapeOf(x) + rank);
  dims.back() = shape::sizeAt(w, 0);
  const DataType xType = ArrayOptions::dataType(x);
  DataType dtype = INT_ARG(0) ? FLOAT32 : xType;
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(requested), 0,
                 "modelopt_fp8_linear: DArg output dtype is not an admitted numeric type");
    REQUIRE_TRUE(INT_ARG(0) == 0 || requested == FLOAT32, 0,
                 "modelopt_fp8_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    dtype = requested;
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', dims));
}

}  // namespace ops
}  // namespace sd
#endif
