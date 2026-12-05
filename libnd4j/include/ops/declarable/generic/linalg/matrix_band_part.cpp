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
// @author GS <sgazeos@gmail.com>, created on 8/22/2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_matrix_band_part)
#include <ops/declarable/headers/parity_ops.h>
#include <ops/declarable/helpers/matrix_band.h>

namespace sd {
namespace ops {
CONFIGURABLE_OP_IMPL(matrix_band_part, 1, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);

  auto output = OUTPUT_VARIABLE(0);

  REQUIRE_TRUE(input->rankOf() >= 2, 0, "matrix_band_part: Input rank should be 2 or greater.");
  // The helpers copy elements of one type T; a differently typed output would be reinterpreted.
  REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
               "matrix_band_part: output data type %s should match input data type %s.",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());
  const LongType N = input->sizeAt(-2);
  const LongType M = input->sizeAt(-1);

  LongType minLower(0LL);
  LongType maxUpper(0LL);
  NDArray* minLowerT = nullptr;
  NDArray* maxUpperT = nullptr;
  // Whether minLower / maxUpper hold the bounds here: integer arguments always, bound tensors only when both host
  // copies are current.
  bool hostBounds = true;
  if (block.width() == 1) {
    REQUIRE_TRUE(block.numI() == 2, 0, "matrix_band_part: min and max band numbers should be given before.");
    minLower = INT_ARG(0);
    maxUpper = INT_ARG(1);
  } else {
    REQUIRE_TRUE(block.width() == 3, 0,
                 "matrix_band_part: min and max band numbers should be given as scalars before.");
    minLowerT = INPUT_VARIABLE(1);
    maxUpperT = INPUT_VARIABLE(2);
    REQUIRE_TRUE(minLowerT->isScalar() && maxUpperT->isScalar(), 0,
                 "matrix_band_part: min and max should be scalars, but %i and %i ranks given", minLowerT->rankOf(),
                 maxUpperT->rankOf());
    REQUIRE_TRUE(isIntegerScalarType(minLowerT->dataType()) && isIntegerScalarType(maxUpperT->dataType()),
                 0, "matrix_band_part: min and max should be integer scalars, but %s and %s given",
                 DataTypeUtils::asString(minLowerT->dataType()).c_str(),
                 DataTypeUtils::asString(maxUpperT->dataType()).c_str());
    // Bound tensors whose host copies are current (constants, host-written placeholders, every CPU buffer) are read
    // here, without any coherence call, and refuse at the call. Bounds produced on the device are never read back:
    // the CUDA kernel reads both on every launch (a CUDA-graph replay applies the bounds of that replay) and records
    // a refused one in the device's kernel status record, with the same text.
    hostBounds = minLowerT->isActualOnHostSide() && maxUpperT->isActualOnHostSide() &&
                 minLowerT->buffer() != nullptr && maxUpperT->buffer() != nullptr;
    if (hostBounds) {
      minLower = integerScalarAsLong(minLowerT->buffer(), minLowerT->dataType());
      maxUpper = integerScalarAsLong(maxUpperT->buffer(), maxUpperT->dataType());
    }
  }
  // Negative values mean "keep all bands on that side", so they are always valid
  // Non-negative values must be <= N (for lower) or <= M (for upper), TF's rule: a value equal to its extent keeps
  // that whole side, as a negative one does
  REQUIRE_TRUE(!hostBounds || helpers::matrixBandBoundAdmits(minLower, N), 0,
               "matrix_band_part: lower diagonal count %lld should be negative (keep all) or at most %lld.",
               static_cast<long long>(minLower), static_cast<long long>(N));
  REQUIRE_TRUE(!hostBounds || helpers::matrixBandBoundAdmits(maxUpper, M), 0,
               "matrix_band_part: upper diagonal count %lld should be negative (keep all) or at most %lld.",
               static_cast<long long>(maxUpper), static_cast<long long>(M));

  // Bound tensors always reach the helper as tensors, so the kernel reads them on every launch.
  if (minLowerT != nullptr) {
    helpers::matrixBandPart(block.launchContext(), input, output, minLowerT, maxUpperT);
  } else {
    helpers::matrixBandPart(block.launchContext(), input, output, minLower, maxUpper);
  }
  return Status::OK;
}
DECLARE_SYN(band_part, matrix_band_part);
}  // namespace ops

DECLARE_TYPES(matrix_band_part) {
  // ADR-0203 section 2: every output element is a copy of one input element or the +0 fill.
  getOpDescriptor()->addTraits(OP_TRAIT_STRUCTURAL_MOVE);
  // The tensor form's lower and upper bounds (inputs 1, 2) are CONTROL inputs (ADR-0166 "Input roles"), read as numbers
  // by the band-mask position program.
  getOpDescriptor()->addInputRole(InputRole::CONTROL, {1, 2}, 3, 3);

  // A masked copy like TF's MatrixBandPart, which takes bool too: helpers::matrixBandPart covers SD_COMMON_TYPES
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedOutputTypes(0, {ALL_INTS, ALL_FLOATS, BOOL});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
}  // namespace sd

#endif
