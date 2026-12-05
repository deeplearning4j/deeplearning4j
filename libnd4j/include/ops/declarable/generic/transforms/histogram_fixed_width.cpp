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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 31.08.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_histogram_fixed_width)

#include <ops/declarable/headers/transforms.h>
#include <ops/declarable/helpers/histogramFixedWidth.h>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(histogram_fixed_width, 2, 1, false, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto range = INPUT_VARIABLE(1);
  auto output = OUTPUT_VARIABLE(0);

  const int nbins =
      block.width() == 3 ? INPUT_VARIABLE(2)->e<int>(0) : block.getIArguments()->empty() ? 100 : INT_ARG(0);

  const double leftEdge = range->e<double>(0);
  const double rightEdge = range->e<double>(1);

  REQUIRE_TRUE(leftEdge < rightEdge, 0,
               "HISTOGRAM_FIXED_WIDTH OP: wrong content of range input array, bottom_edge must be smaller than "
               "top_edge, but got %f and %f correspondingly !",
               leftEdge, rightEdge);
  REQUIRE_TRUE(nbins >= 1, 0,
               "HISTOGRAM_FIXED_WIDTH OP: wrong nbins value, expected value should be >= 1, however got %i instead !",
               nbins);

  helpers::histogramFixedWidth(block.launchContext(), *input, *range, *output);

  return sd::Status::OK;
}

DECLARE_TYPES(histogram_fixed_width) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS, ALL_INTS, BOOL})->setAllowedOutputTypes({ALL_INDICES});
  // The shape function sizes the output by nbins, input 2 of the three-input form; no other input's values shape it.
  getOpDescriptor()->setShapeValueInputs({2});
  getOpDescriptor()->addTraits(OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_DATA_DEPENDENT);
}

//////////////////////////////////////////////////////////////////////////
DECLARE_SHAPE_FN(histogram_fixed_width) {
  const int nbins =
      block.width() == 3 ? INPUT_VARIABLE(2)->e<int>(0) : block.getIArguments()->empty() ? 100 : INT_ARG(0);
  auto outShapeInfo = ConstantShapeHelper::getInstance().vectorShapeInfo(nbins, DataType::INT64);
  return SHAPELIST(outShapeInfo);
}

}  // namespace ops
}  // namespace sd

#endif
