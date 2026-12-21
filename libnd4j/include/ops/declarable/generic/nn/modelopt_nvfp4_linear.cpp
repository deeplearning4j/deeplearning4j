/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear)
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/modelopt_linear.h>
#include <helpers/ConstantShapeHelper.h>
#include <cstdint>

namespace sd {
namespace ops {

// Distinct DataBuffer wrappers can still cover overlapping external storage.
static bool modelOptNvfp4StorageAliases(NDArray* a, NDArray* b) {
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

CUSTOM_OP_IMPL(modelopt_nvfp4_linear, 4, 1, false, 0, 1) {
  using Format = helpers::ModelOptNvfp4;
  REQUIRE_TRUE(block.width() == 4, 0, "modelopt_nvfp4_linear: exactly four inputs required");
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto scales = INPUT_VARIABLE(2);
  auto global = INPUT_VARIABLE(3);
  auto z = OUTPUT_VARIABLE(0);
  REQUIRE_TRUE(block.numI() == 1 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
               (INT_ARG(0) == 0 || INT_ARG(0) == 1), 0,
               "modelopt_nvfp4_linear: floatOutput must be 0 or 1 (one IArg, at most one DArg)");
  REQUIRE_TRUE(x->rankOf() >= 1 && w->rankOf() == 2 && scales->rankOf() == 2, 0,
               "modelopt_nvfp4_linear: expected X[...,K], W[N,K/2], scales[N,K/16]");
  const LongType k = x->sizeAt(-1);
  const LongType n = w->sizeAt(0);
  REQUIRE_TRUE(k % Format::kBlockLength == 0 && w->sizeAt(1) == k / Format::kWeightsPerStorage &&
               scales->sizeAt(0) == n && scales->sizeAt(1) == k / Format::kBlockLength, 0,
               "modelopt_nvfp4_linear: inconsistent packed shapes or K not divisible by 16");
  REQUIRE_TRUE(global->rankOf() == 0 && global->lengthOf() == 1, 0,
               "modelopt_nvfp4_linear: global_scale must be a nonempty scalar");
  REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(x->dataType()) &&
               w->dataType() == DataTypeUtils::fromT<Format::Storage>() &&
               scales->dataType() == DataTypeUtils::fromT<Format::ScaleStorage>() &&
               global->dataType() == DataTypeUtils::fromT<Format::Scale>(), 0,
               "modelopt_nvfp4_linear: invalid input dtypes");
  DataType expectedOut = INT_ARG(0) ? FLOAT32 : x->dataType();
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(requested), 0,
                 "modelopt_nvfp4_linear: DArg output dtype is not an admitted numeric type");
    REQUIRE_TRUE(INT_ARG(0) == 0 || requested == FLOAT32, 0,
                 "modelopt_nvfp4_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    expectedOut = requested;
  }
  REQUIRE_TRUE(z->dataType() == expectedOut && z->rankOf() == x->rankOf() &&
               z->sizeAt(-1) == n, 0, "modelopt_nvfp4_linear: incorrect output shape or dtype");
  for (int d = 0; d < x->rankOf() - 1; ++d)
    REQUIRE_TRUE(z->sizeAt(d) == x->sizeAt(d), 0, "modelopt_nvfp4_linear: output leading dimensions differ");
  for (auto input : {x, w, scales, global})
    REQUIRE_TRUE(!modelOptNvfp4StorageAliases(z, input), 0,
                 "modelopt_nvfp4_linear: output must not alias an input");
  helpers::modelOptLinear<Format>(block.launchContext(), x, w, scales, global, z);
  return Status::OK;
}

DECLARE_TYPES(modelopt_nvfp4_linear) {
  using Format = helpers::ModelOptNvfp4;
  // X and Y (same-type, floatOutput=1 -> FLOAT32, or D_ARG(0)): every numeric type, FP8 included
  // (modelOptActivationTypeAdmitted); FP32 compute (FP64 for DOUBLE), sd_cast store.
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2})
      ->setAllowedInputTypes(1, {DataTypeUtils::fromT<Format::Storage>()})
      ->setAllowedInputTypes(2, {DataTypeUtils::fromT<Format::ScaleStorage>()})
      ->setAllowedInputTypes(3, {DataTypeUtils::fromT<Format::Scale>()})
      ->setAllowedOutputTypes({ALL_FLOATS, ALL_INTS, sd::DataType::FLOAT8, sd::DataType::FLOAT8_E5M2})
      ->setShapeValueInputs({})->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(modelopt_nvfp4_linear) {
  using Format = helpers::ModelOptNvfp4;
  REQUIRE_TRUE(block.numI() == 1 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1 &&
               (INT_ARG(0) == 0 || INT_ARG(0) == 1), 0,
               "modelopt_nvfp4_linear: floatOutput must be 0 or 1 (one IArg, at most one DArg)");
  REQUIRE_TRUE(inputShape->size() == 4, 0, "modelopt_nvfp4_linear: exactly four inputs required");
  auto x = inputShape->at(0);
  auto w = inputShape->at(1);
  auto s = inputShape->at(2);
  auto g = inputShape->at(3);
  REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(ArrayOptions::dataType(x)) &&
               ArrayOptions::dataType(w) == DataTypeUtils::fromT<Format::Storage>() &&
               ArrayOptions::dataType(s) == DataTypeUtils::fromT<Format::ScaleStorage>() &&
               ArrayOptions::dataType(g) == DataTypeUtils::fromT<Format::Scale>(), 0,
               "modelopt_nvfp4_linear: invalid input dtypes");
  const int rank = shape::rank(x);
  REQUIRE_TRUE(rank >= 1 && shape::rank(w) == 2 && shape::rank(s) == 2 && shape::rank(g) == 0 &&
               !shape::isEmptyConst(g), 0, "modelopt_nvfp4_linear: incorrect input ranks");
  const LongType k = shape::sizeAt(x, rank - 1);
  const LongType n = shape::sizeAt(w, 0);
  REQUIRE_TRUE(k >= 0 && n >= 0 && k % Format::kBlockLength == 0 &&
               shape::sizeAt(w, 1) == k / Format::kWeightsPerStorage && shape::sizeAt(s, 0) == n &&
               shape::sizeAt(s, 1) == k / Format::kBlockLength, 0,
               "modelopt_nvfp4_linear: inconsistent packed shapes or K not divisible by 16");
  std::vector<LongType> dims(shape::shapeOf(x), shape::shapeOf(x) + rank);
  dims.back() = n;
  const DataType xType = ArrayOptions::dataType(x);
  DataType dtype = INT_ARG(0) ? FLOAT32 : xType;
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::modelOptActivationTypeAdmitted(requested), 0,
                 "modelopt_nvfp4_linear: DArg output dtype is not an admitted numeric type");
    REQUIRE_TRUE(INT_ARG(0) == 0 || requested == FLOAT32, 0,
                 "modelopt_nvfp4_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    dtype = requested;
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', dims));
}

CUSTOM_OP_IMPL(modelopt_fp8_to_nvfp4, 2, 3, false, 0, 0) {
  using Format = helpers::ModelOptNvfp4;
  REQUIRE_TRUE(block.width() == 2, 0, "modelopt_fp8_to_nvfp4: exactly two inputs required");
  auto w = INPUT_VARIABLE(0);
  auto scale = INPUT_VARIABLE(1);
  auto packed = OUTPUT_VARIABLE(0);
  auto blockScales = OUTPUT_VARIABLE(1);
  auto globalScale = OUTPUT_VARIABLE(2);
  REQUIRE_TRUE(block.numI() == 0 && block.numT() == 0 && block.numB() == 0 && block.numD() == 0, 0,
               "modelopt_fp8_to_nvfp4: takes no scalar arguments");
  REQUIRE_TRUE(w->rankOf() == 2 && w->dataType() == DataType::FLOAT8, 0,
               "modelopt_fp8_to_nvfp4: input 0 must be rank-2 FLOAT8 [N, K]");
  const LongType n = w->sizeAt(0);
  const LongType k = w->sizeAt(1);
  REQUIRE_TRUE(n > 0 && k > 0 && (k % Format::kBlockLength) == 0, 0,
               "modelopt_fp8_to_nvfp4: requires N > 0, K > 0, K divisible by 16");
  REQUIRE_TRUE(scale->dataType() == DataType::FLOAT32 &&
                   helpers::modelOptFp8WeightOnlyScaleShapeValid(scale->shapeInfo(), n),
               0, "modelopt_fp8_to_nvfp4: input 1 must be FLOAT32 per-tensor or per-channel [N] scale");
  REQUIRE_TRUE(packed->rankOf() == 2 && packed->dataType() == DataType::UINT8 &&
                   packed->sizeAt(0) == n && packed->sizeAt(1) == k / Format::kWeightsPerStorage,
               0, "modelopt_fp8_to_nvfp4: output 0 must be UINT8 [N, K/2]");
  REQUIRE_TRUE(blockScales->rankOf() == 2 && blockScales->dataType() == DataType::FLOAT8 &&
                   blockScales->sizeAt(0) == n && blockScales->sizeAt(1) == k / Format::kBlockLength,
               0, "modelopt_fp8_to_nvfp4: output 1 must be FLOAT8 [N, K/16]");
  REQUIRE_TRUE(globalScale->rankOf() == 0 && globalScale->lengthOf() == 1 &&
                   globalScale->dataType() == DataType::FLOAT32,
               0, "modelopt_fp8_to_nvfp4: output 2 must be FLOAT32 scalar");
  for (auto out : {packed, blockScales, globalScale}) {
    for (auto in : {w, scale}) {
      REQUIRE_TRUE(!modelOptNvfp4StorageAliases(out, in), 0,
                   "modelopt_fp8_to_nvfp4: output must not alias an input");
    }
  }
  REQUIRE_TRUE(!modelOptNvfp4StorageAliases(packed, blockScales) &&
                   !modelOptNvfp4StorageAliases(packed, globalScale) &&
                   !modelOptNvfp4StorageAliases(blockScales, globalScale),
               0, "modelopt_fp8_to_nvfp4: outputs must not alias each other");
  helpers::modelOptFp8ToNvfp4(block.launchContext(), w, scale, packed, blockScales, globalScale);
  return Status::OK;
}

DECLARE_TYPES(modelopt_fp8_to_nvfp4) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {sd::DataType::FLOAT8})
      ->setAllowedInputTypes(1, {sd::DataType::FLOAT32})
      ->setAllowedOutputTypes(0, {sd::DataType::UINT8})
      ->setAllowedOutputTypes(1, {sd::DataType::FLOAT8})
      ->setAllowedOutputTypes(2, {sd::DataType::FLOAT32})
      ->setShapeValueInputs({})
      ->addTraits(OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(modelopt_fp8_to_nvfp4) {
  using Format = helpers::ModelOptNvfp4;
  REQUIRE_TRUE(inputShape->size() == 2, 0, "modelopt_fp8_to_nvfp4: exactly two inputs required");
  auto w = inputShape->at(0);
  auto scale = inputShape->at(1);
  REQUIRE_TRUE(ArrayOptions::dataType(w) == DataType::FLOAT8 && shape::rank(w) == 2, 0,
               "modelopt_fp8_to_nvfp4: input 0 must be rank-2 FLOAT8 [N, K]");
  const LongType n = shape::sizeAt(w, 0);
  const LongType k = shape::sizeAt(w, 1);
  REQUIRE_TRUE(n > 0 && k > 0 && (k % Format::kBlockLength) == 0, 0,
               "modelopt_fp8_to_nvfp4: requires N > 0, K > 0, K divisible by 16");
  REQUIRE_TRUE(ArrayOptions::dataType(scale) == DataType::FLOAT32 &&
                   helpers::modelOptFp8WeightOnlyScaleShapeValid(scale, n),
               0, "modelopt_fp8_to_nvfp4: input 1 must be FLOAT32 per-tensor or per-channel [N] scale");
  auto packedShape = ConstantShapeHelper::getInstance().createShapeInfo(
      DataType::UINT8, 'c', {n, k / Format::kWeightsPerStorage});
  auto scaleShape = ConstantShapeHelper::getInstance().createShapeInfo(
      DataType::FLOAT8, 'c', {n, k / Format::kBlockLength});
  auto globalShape = ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::FLOAT32);
  return SHAPELIST(packedShape, scaleShape, globalShape);
}

}  // namespace ops
}  // namespace sd
#endif
