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

  LongType minLower(0LL);
  LongType maxUpper(0LL);
  if (block.width() == 1) {
    REQUIRE_TRUE(block.numI() == 2, 0, "matrix_band_part: min and max band numbers should be given before.");
    minLower = INT_ARG(0);
    maxUpper = INT_ARG(1);
  } else {
    REQUIRE_TRUE(block.width() == 3, 0,
                 "matrix_band_part: min and max band numbers should be given as scalars before.");
    auto minLowerT = INPUT_VARIABLE(1);
    auto maxUpperT = INPUT_VARIABLE(2);
    REQUIRE_TRUE(minLowerT->isScalar() && maxUpperT->isScalar(), 0,
                 "matrix_band_part: min and max should be scalars, but %i and %i ranks given", minLowerT->rankOf(),
                 maxUpperT->rankOf());
    minLower = minLowerT->e<LongType>(0);
    maxUpper = maxUpperT->e<LongType>(0);
  }
  REQUIRE_TRUE(input->rankOf() >= 2, 0, "matrix_band_part: Input rank should be 2 or greater.");
  LongType N = input->sizeAt(-2);
  LongType M = input->sizeAt(-1);
  // Negative values mean "keep all bands on that side", so they are always valid
  // Non-negative values must be < N (for lower) or < M (for upper)
  REQUIRE_TRUE(minLower < 0 || minLower < N, 0, "matrix_band_part: lower diagonal count %lld should be negative (keep all) or less than %lld.",
               static_cast<long long>(minLower), static_cast<long long>(N));
  REQUIRE_TRUE(maxUpper < 0 || maxUpper < M, 0, "matrix_band_part: upper diagonal count %lld should be negative (keep all) or less than %lld.",
               static_cast<long long>(maxUpper), static_cast<long long>(M));
  // The helpers copy elements of one type T; a differently typed output would be reinterpreted.
  REQUIRE_TRUE(output->dataType() == input->dataType(), 0,
               "matrix_band_part: output data type %s should match input data type %s.",
               DataTypeUtils::asString(output->dataType()).c_str(), DataTypeUtils::asString(input->dataType()).c_str());

  helpers::matrixBandPart(block.launchContext(), input, output, minLower, maxUpper);
  return Status::OK;
}
DECLARE_SYN(band_part, matrix_band_part);
}  // namespace ops

DECLARE_TYPES(matrix_band_part) {

  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_INTS, ALL_FLOATS})
      ->setAllowedInputTypes(1, {ALL_INTS})
      ->setAllowedInputTypes(2, {ALL_INTS})
      ->setAllowedInputTypes({ALL_INTS, ALL_FLOATS});
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}
}  // namespace sd

#endif
