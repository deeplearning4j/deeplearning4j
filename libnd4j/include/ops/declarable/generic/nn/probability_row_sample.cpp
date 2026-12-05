/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_probability_row_sample)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/speculative_decoding.h>

#include <memory>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(probability_row_sample, 1, 1, false, 0, 0) {
  auto probabilities = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  // Any layout: the helper addresses the weights through their own shape and strides (logical C order).
  REQUIRE_TRUE(DataTypeUtils::isR(probabilities->dataType()), 0,
               "probability_row_sample: probabilities must be floating weights");
  REQUIRE_TRUE(block.getIArguments()->size() >= 2, 0,
               "probability_row_sample: needs the root seed and the first stream row as Int args");
  const LongType rootSeed = INT_ARG(0);
  const LongType firstRow = INT_ARG(1);
  REQUIRE_TRUE(rootSeed > 0, 0, "probability_row_sample: rootSeed must be a positive resolved step root, got %lld",
               static_cast<long long>(rootSeed));
  REQUIRE_TRUE(firstRow >= 0, 0, "probability_row_sample: firstRow must be non-negative, got %lld",
               static_cast<long long>(firstRow));

  // The draw is the seed-taking helper (speculative_decoding.h probabilityRowSampleFromSeed): it
  // draws the Philox uniforms rows firstRow + i internally (CPU / CUDA) and runs the index-order
  // draw; on Vulkan it dispatches this op, whose program draws in-kernel from the same (seed, rows)
  // -- pre-drawn uniforms could not enter a device program.
  helpers::probabilityRowSampleFromSeed(probabilities, rootSeed, firstRow, output, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(probability_row_sample) {
  getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS});
  getOpDescriptor()->setAllowedOutputTypes({INT64});
  // The draw is a pure function of the stored rows and the root seed: no generator read, no
  // advance. DATA_MOVEMENT: the row composes the decode family's stored probability rows.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(probability_row_sample) {
  auto inShape = inputShape->at(0);
  // One token per probability row: the row count of any-rank weights (rows of the last axis, logical C order).
  LongType rows = 1;
  for (int d = 0; d < shape::rank(inShape) - 1; d++) rows *= shape::sizeAt(inShape, d);
  if (shape::rank(inShape) == 0) rows = 1;
  return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(rows, INT64));
}

}  // namespace ops
}  // namespace sd

#endif
