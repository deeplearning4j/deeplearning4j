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
#if NOT_EXCLUDED(OP_speculative_verify)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/speculative_decoding.h>

#include <memory>
#include <vector>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(speculative_verify, 2, 2, false, 0, 0) {
  auto targetProbs = INPUT_VARIABLE(0);
  // Input 1 is the draft distributions when present (two inputs); one input verifies point-mass
  // drafts (the n-gram proposer) and input 0 is then the draft ids.
  const bool stochastic = block.width() >= 3;
  auto draftProbs = stochastic ? INPUT_VARIABLE(1) : nullptr;
  auto draftTokenIds = INPUT_VARIABLE(stochastic ? 2 : 1);
  auto outputTokenIds = OUTPUT_VARIABLE(0);
  auto numAccepted = OUTPUT_VARIABLE(1);

  REQUIRE_TRUE(block.getIArguments()->size() >= 1, 0,
               "speculative_verify: needs the step root seed as Int arg 0");
  const LongType rootSeed = INT_ARG(0);
  // The verification row base: default kSpeculativeVerifyRowBase (1) so the accept uniforms sit
  // at rows base + r and the single draw at base + K, whatever number of drafts a step proposed.
  const LongType rowBase =
      block.getIArguments()->size() > 1 ? INT_ARG(1) : ops::helpers::kSpeculativeVerifyRowBase;
  REQUIRE_TRUE(rootSeed > 0, 0, "speculative_verify: rootSeed must be a positive resolved step root, got %lld",
               static_cast<long long>(rootSeed));
  REQUIRE_TRUE(rowBase >= 1, 0,
               "speculative_verify: rowBase must be >= 1 (row 0 is the scalar sampler's own), got %lld",
               static_cast<long long>(rowBase));

  // Operands treeSpeculativeSamplingCheck validates (shared with every backend) are checked by the
  // seed-taking helper below BEFORE it allocates anything, so a structural error never allocates.
  // The draw + verify is the seed-taking helper (speculative_decoding.h
  // treeSpeculativeSamplingFromSeed): it draws the Philox uniforms rows base + r internally
  // (CPU / CUDA) and verifies; on Vulkan it dispatches this op, whose program draws in-kernel from
  // the same (seed, rows) -- pre-drawn uniforms could not enter a device program.
  helpers::treeSpeculativeSamplingFromSeed(block.launchContext(), targetProbs, draftProbs, draftTokenIds,
                                           rootSeed, rowBase, outputTokenIds, numAccepted);

  return sd::Status::OK;
}

DECLARE_TYPES(speculative_verify) {
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
  // Input 1 is the draft distributions in the three-input form and the integer draft ids in the
  // two-input (point-mass) form, so it admits both. The per-form rule is the shared structural
  // check every backend runs before allocating (treeSpeculativeSamplingCheck: draftProbs takes
  // targetProbs' floating dtype, the drafts are any integer type -- speculativeDraftIdsTypeAdmitted;
  // a UINT64 id >= 2^63 saturates beyond every vocab, so its draft is rejected).
  getOpDescriptor()->setAllowedInputTypes(1, {ALL_FLOATS, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64});
  getOpDescriptor()->setAllowedInputTypes(2, {INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64});
  getOpDescriptor()->setAllowedOutputTypes({INT64});
  // The verification is a pure function of the stored rows, the drafts and the root seed: no
  // generator read, no advance. DATA_MOVEMENT: the row composes the decode family's stored rows.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(speculative_verify) {
  auto inShape = inputShape->at(0);
  REQUIRE_TRUE(shape::rank(inShape) == 3, 0,
               "speculative_verify: targetProbs must be [1, K+1, vocab]");
  const LongType specLen = shape::sizeAt(inShape, 1) - 1;
  return SHAPELIST(
      ConstantShapeHelper::getInstance().createShapeInfo(INT64, 'c', std::vector<LongType>{1, specLen + 1}),
      ConstantShapeHelper::getInstance().vectorShapeInfo(1, INT64));
}

}  // namespace ops
}  // namespace sd

#endif
