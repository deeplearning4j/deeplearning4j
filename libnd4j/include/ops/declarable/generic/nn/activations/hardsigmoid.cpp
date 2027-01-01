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
#if NOT_EXCLUDED(OP_hardsigmoid)

#include <ops/declarable/headers/activations.h>
#include <ops/declarable/headers/boolean.h>
#include <ops/declarable/helpers/legacy_helpers.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(hardsigmoid, 1, 1, true, -2, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const bool hasCustomParams = block.numT() >= 2;
  const double alpha = hasCustomParams ? T_ARG(0) : 0.2;
  const double beta = hasCustomParams ? T_ARG(1) : 0.5;

  if (!hasCustomParams || (alpha == 0.2 && beta == 0.5)) {
    input->applyTransform(transform::HardSigmoid, output);
    STORE_RESULT(output);
    return Status::OK;
  }

  // TVM PR #21411: when alpha == 0, naive constant-folding of 0 * x + beta
  // destroys IEEE-754 nonfinite semantics (0 * +-inf = NaN, 0 * NaN = NaN).
  // Select clip(beta, 0, 1) for finite inputs and NaN of output dtype otherwise.
  if (alpha == 0.0) {
    const double clampedBeta = std::isnan(beta) ? beta : std::min(1.0, std::max(0.0, beta));
    if (output->isEmpty()) {
      STORE_RESULT(output);
      return Status::OK;
    }
    auto* shapeVec = output->getShapeAsVector();
    std::vector<LongType> shape(*shapeVec);
    delete shapeVec;
    NDArray isFin('c', shape, DataType::BOOL, block.launchContext());
    input->applyTransform(transform::IsFinite, &isFin);
    NDArray finiteArr('c', shape, output->dataType(), block.launchContext());
    finiteArr = clampedBeta;
    NDArray nanArr('c', shape, output->dataType(), block.launchContext());
    nanArr = std::numeric_limits<double>::quiet_NaN();
    sd::ops::Where whereOp;
    const Status st = whereOp.execute({&isFin, &finiteArr, &nanArr}, {output});
    STORE_RESULT(output);
    return st;
  }

  // Custom non-zero (alpha, beta): compute clip(alpha * x + beta, 0, 1) in
  // FLOAT32 when storing HALF/BFLOAT16 (or output dtype for FLOAT32/DOUBLE),
  // matching lstmHardSigmoid_ and preserving NaN / +-Inf semantics even when
  // a vendor ClipByValue helper (e.g. oneDNN eltwise_clip) clamps NaN to 0.
  if (output->isEmpty()) {
    STORE_RESULT(output);
    return Status::OK;
  }
  const DataType outType = output->dataType();
  const DataType workType =
      (outType == DataType::HALF || outType == DataType::BFLOAT16) ? DataType::FLOAT32 : outType;
  NDArray* work = input->cast(workType);
  ExtraArguments affineArgs({alpha, beta});
  work->applyTransform(transform::Affine, work, &affineArgs);
  auto* shapeVec = work->getShapeAsVector();
  std::vector<LongType> shape(*shapeVec);
  delete shapeVec;
  NDArray isNan('c', shape, DataType::BOOL, block.launchContext());
  work->applyTransform(transform::IsNan, &isNan);
  NDArray clipped('c', shape, workType, block.launchContext());
  ExtraArguments clipArgs({0.0, 1.0});
  work->applyTransform(transform::ClipByValue, &clipped, &clipArgs);
  NDArray resolved('c', shape, workType, block.launchContext());
  sd::ops::Where whereOp;
  const Status st = whereOp.execute({&isNan, work, &clipped}, {&resolved});
  output->assign(&resolved);
  delete work;
  STORE_RESULT(output);

  return st;
}

DECLARE_TYPES(hardsigmoid) {
  // FP8 values compute in FLOAT32 and round once (ADR-0166): the transform selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION);
}

CONFIGURABLE_OP_IMPL(hardsigmoid_bp, 2, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto epsilon = INPUT_VARIABLE(1);

  auto z = OUTPUT_VARIABLE(0);

  // x is declared ANY but the helper computes the gradient in a float type. When x is
  // already float, keep the float-to-float bridge (cast epsilon down to x's own precision
  // when they differ). When x is not float, that direction would truncate the real gradient
  // to an integer/bool, so cast x up to epsilon's float dtype instead.
  NDArray* inputCast = nullptr;
  NDArray* epsilonCast = nullptr;
  NDArray* inputToUse = input;
  NDArray* epsilonToUse = epsilon;
  if (!DataTypeUtils::isR(input->dataType())) {
    inputCast = input->cast(epsilon->dataType());
    inputToUse = inputCast;
  } else if (epsilon->dataType() != input->dataType()) {
    epsilonCast = epsilon->cast(input->dataType());
    epsilonToUse = epsilonCast;
  }
  helpers::hardSigmoidDerivative(block.launchContext(), inputToUse, epsilonToUse, z);
  delete inputCast;
  delete epsilonCast;
  return Status::OK;
}

DECLARE_TYPES(hardsigmoid_bp) {
  // FP8 operands compute in FLOAT32 and round once (ADR-0166): the derivative helper selects no FP8 type.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING |
                               OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD | OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedOutputTypes(0, {ALL_FLOATS})
      // x and dL/dz both arrive in the output's type (ADR-0131): x's own floating type, or dL/dz's when x is not
      // floating (DataTypeAdmission.h), so neither is narrowed.
      ->setValueInputs({0, 1});
}
}  // namespace ops
}  // namespace sd

#endif
