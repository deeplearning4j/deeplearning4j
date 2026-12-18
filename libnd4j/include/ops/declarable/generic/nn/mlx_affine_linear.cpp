/* SPDX-License-Identifier: Apache-2.0 */
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_mlx_affine_linear)
#include <helpers/ConstantShapeHelper.h>
#include <ops/declarable/CustomOperations.h>
#include <ops/declarable/headers/llm.h>
#include <ops/declarable/helpers/mlx_affine_linear.h>

#include <cstdint>
#include <vector>

namespace sd {
namespace ops {

static bool mlxAffineStorageAliases(NDArray* a, NDArray* b) {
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

CUSTOM_OP_IMPL(mlx_affine_linear, 4, 1, false, 0, 3) {
  REQUIRE_TRUE(block.width() == 4, 0, "mlx_affine_linear: exactly four inputs required (x, w, scales, biases)");
  auto x = INPUT_VARIABLE(0);
  auto w = INPUT_VARIABLE(1);
  auto scales = INPUT_VARIABLE(2);
  auto biases = INPUT_VARIABLE(3);
  auto z = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(block.numI() == 3 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1, 0,
               "mlx_affine_linear: requires 3 IArgs [groupSize, bits, floatOutput] and at most 1 DArg");
  const int groupSize = static_cast<int>(INT_ARG(0));
  const int bits = static_cast<int>(INT_ARG(1));
  const LongType floatOutput = INT_ARG(2);
  REQUIRE_TRUE(helpers::mlxAffineGroupSizeAdmitted(groupSize), 0,
               "mlx_affine_linear: unsupported groupSize %d (expected 32, 64, or 128)", groupSize);
  REQUIRE_TRUE(helpers::mlxAffineBitsAdmitted(bits), 0,
               "mlx_affine_linear: unsupported bits %d (expected 2, 3, 4, 5, 6, or 8)", bits);
  REQUIRE_TRUE(floatOutput == 0 || floatOutput == 1, 0,
               "mlx_affine_linear: floatOutput must be 0 or 1, got %lld", (long long)floatOutput);

  REQUIRE_TRUE(x->rankOf() >= 1 && w->rankOf() == 2 && scales->rankOf() == 2 && biases->rankOf() == 2, 0,
               "mlx_affine_linear: expected X[...,K], W[N,K*bits/32], scales[N,K/groupSize], biases[N,K/groupSize]");
  const LongType k = x->sizeAt(-1);
  const LongType n = w->sizeAt(0);
  REQUIRE_TRUE(k >= 0 && n >= 0 && (k % groupSize == 0) && ((k * bits) % 32 == 0), 0,
               "mlx_affine_linear: K=%lld must be divisible by groupSize=%d and K*bits divisible by 32",
               (long long)k, groupSize);
  const LongType expectedPackedK = (k * bits) / 32;
  const LongType expectedGroups = k / groupSize;
  REQUIRE_TRUE(w->sizeAt(1) == expectedPackedK && scales->sizeAt(0) == n && scales->sizeAt(1) == expectedGroups &&
                   biases->sizeAt(0) == n && biases->sizeAt(1) == expectedGroups,
               0, "mlx_affine_linear: inconsistent packed weight/scale/bias shapes");

  REQUIRE_TRUE(helpers::mlxAffineFloatTypeAdmitted(x->dataType()) && w->dataType() == DataType::UINT32 &&
                   helpers::mlxAffineFloatTypeAdmitted(scales->dataType()) &&
                   helpers::mlxAffineFloatTypeAdmitted(biases->dataType()),
               0, "mlx_affine_linear: expected float X/scales/biases and UINT32 packed weights");

  DataType expectedOut = floatOutput ? FLOAT32 : x->dataType();
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::mlxAffineFloatTypeAdmitted(requested), 0,
                 "mlx_affine_linear: DArg output dtype must be an admitted floating-point type");
    REQUIRE_TRUE(floatOutput == 0 || requested == FLOAT32, 0,
                 "mlx_affine_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    expectedOut = requested;
  }
  REQUIRE_TRUE(z->dataType() == expectedOut && z->rankOf() == x->rankOf() && z->sizeAt(-1) == n, 0,
               "mlx_affine_linear: incorrect output shape or dtype");
  for (int d = 0; d < x->rankOf() - 1; ++d) {
    REQUIRE_TRUE(z->sizeAt(d) == x->sizeAt(d), 0, "mlx_affine_linear: output leading dimensions differ");
  }
  for (auto input : {x, w, scales, biases}) {
    REQUIRE_TRUE(!mlxAffineStorageAliases(z, input), 0, "mlx_affine_linear: output must not alias an input");
  }

  helpers::mlxAffineLinear(block.launchContext(), x, w, scales, biases, z, groupSize, bits);
  return Status::OK;
}

DECLARE_TYPES(mlx_affine_linear) {
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS})
      ->setAllowedInputTypes(1, {sd::DataType::UINT32})
      ->setAllowedInputTypes(2, {ALL_FLOATS})
      ->setAllowedInputTypes(3, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS})
      ->setShapeValueInputs({})
      ->addTraits(OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(mlx_affine_linear) {
  REQUIRE_TRUE(block.numI() == 3 && block.numT() == 0 && block.numB() == 0 && block.numD() <= 1, 0,
               "mlx_affine_linear: requires 3 IArgs [groupSize, bits, floatOutput] and at most 1 DArg");
  REQUIRE_TRUE(inputShape->size() == 4, 0, "mlx_affine_linear: exactly four inputs required");
  const int groupSize = static_cast<int>(INT_ARG(0));
  const int bits = static_cast<int>(INT_ARG(1));
  const LongType floatOutput = INT_ARG(2);
  REQUIRE_TRUE(helpers::mlxAffineGroupSizeAdmitted(groupSize), 0,
               "mlx_affine_linear: unsupported groupSize %d (expected 32, 64, or 128)", groupSize);
  REQUIRE_TRUE(helpers::mlxAffineBitsAdmitted(bits), 0,
               "mlx_affine_linear: unsupported bits %d (expected 2, 3, 4, 5, 6, or 8)", bits);
  REQUIRE_TRUE(floatOutput == 0 || floatOutput == 1, 0, "mlx_affine_linear: floatOutput must be 0 or 1");

  auto x = inputShape->at(0);
  auto w = inputShape->at(1);
  auto s = inputShape->at(2);
  auto b = inputShape->at(3);
  REQUIRE_TRUE(helpers::mlxAffineFloatTypeAdmitted(ArrayOptions::dataType(x)) &&
                   ArrayOptions::dataType(w) == DataType::UINT32 &&
                   helpers::mlxAffineFloatTypeAdmitted(ArrayOptions::dataType(s)) &&
                   helpers::mlxAffineFloatTypeAdmitted(ArrayOptions::dataType(b)),
               0, "mlx_affine_linear: invalid input dtypes");

  const int rank = shape::rank(x);
  REQUIRE_TRUE(rank >= 1 && shape::rank(w) == 2 && shape::rank(s) == 2 && shape::rank(b) == 2, 0,
               "mlx_affine_linear: incorrect input ranks");
  const LongType k = shape::sizeAt(x, rank - 1);
  const LongType n = shape::sizeAt(w, 0);
  REQUIRE_TRUE(k >= 0 && n >= 0 && (k % groupSize == 0) && ((k * bits) % 32 == 0) &&
                   shape::sizeAt(w, 1) == (k * bits) / 32 && shape::sizeAt(s, 0) == n &&
                   shape::sizeAt(s, 1) == k / groupSize && shape::sizeAt(b, 0) == n &&
                   shape::sizeAt(b, 1) == k / groupSize,
               0, "mlx_affine_linear: inconsistent packed weight/scale/bias shapes");

  std::vector<LongType> dims(shape::shapeOf(x), shape::shapeOf(x) + rank);
  dims.back() = n;
  DataType dtype = floatOutput ? FLOAT32 : ArrayOptions::dataType(x);
  if (block.numD() == 1) {
    const DataType requested = D_ARG(0);
    REQUIRE_TRUE(helpers::mlxAffineFloatTypeAdmitted(requested), 0,
                 "mlx_affine_linear: DArg output dtype must be an admitted floating-point type");
    REQUIRE_TRUE(floatOutput == 0 || requested == FLOAT32, 0,
                 "mlx_affine_linear: floatOutput=1 conflicts with non-FLOAT32 DArg");
    dtype = requested;
  }
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', dims));
}

}  // namespace ops
}  // namespace sd
#endif
