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
#if NOT_EXCLUDED(OP_token_sample_probabilities)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/speculative_decoding.h>
#include <ops/declarable/helpers/token_sample.h>

#include <memory>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(token_sample_probabilities, 1, 1, false, 0, 0) {
  auto logits = INPUT_VARIABLE(0);
  auto tokenMask = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  const int rank = logits->rankOf();
  REQUIRE_TRUE(rank >= 1 && rank <= 3, 0,
               "token_sample_probabilities: input must be rank 1, 2, or 3, got %d", rank);

  // Optional input 1: the INT32 token allow-bitmask (helpers::resolveTokenSampleMask, the same
  // layout rule token_sample applies). A column whose bit is clear is a mask sentinel in the
  // stored distribution, exactly as it weighs 0 in token_sample's draw.
  sd::LongType maskRows = 1;
  sd::LongType maskVocab = 0;
  helpers::tokenSampleRowsAndVocab(logits, maskRows, maskVocab);
  helpers::TokenSampleMaskLayout maskLayout;
  const char* maskError = "";
  const bool maskWellFormed = helpers::resolveTokenSampleMask(tokenMask, maskRows, maskVocab, maskLayout, &maskError);
  REQUIRE_TRUE(maskWellFormed, 0, "token_sample_probabilities: %s", maskError);

  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;
  double topP = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.0;
  int topK = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;

  // Optional decode-policy IArg tail after [topK]: [minNewTokens, generatedOffset,
  // stopCount, stopIds...]. While its gate is open the stop ids are masked (the stage
  // tokenSamplePolicy runs before sampling) before the distribution is computed.
  helpers::TokenSamplePolicyTail tail;
  const char* tailError = "";
  const bool tailWellFormed =
      helpers::parseTokenSamplePolicyTail(*block.getIArguments(), 1, tail, &tailError);
  REQUIRE_TRUE(tailWellFormed, 0, "token_sample_probabilities: %s", tailError);

  if (tail.suppresses() || tokenMask != nullptr) {
    // The distribution sweep reads stored values, so the masked / suppressed columns must be
    // materialized as the dtype sentinel in a device-side working copy before it runs (token_sample
    // reads its mask bit inside the sampling kernels instead; here there is no kernel-side bit read).
    //   mask only:  one fused copy + mask pass (applyTokenSampleMask) into a fresh array;
    //   tail only:  a dup of the logits, then suppressStopTokens in place (token_sample's own order);
    //   both:       the fused copy + mask pass, then suppression on the copy (both write the same
    //               sentinel, so the order cannot disagree).
    // The working copy is retired through MmulHelper::deleteTemporary like token_sample's.
    NDArray* working = nullptr;
    if (tokenMask != nullptr) {
      working = new NDArray('c', *logits->getShapeAsVector(), logits->dataType(), block.launchContext());
      helpers::applyTokenSampleMask(logits, working, tokenMask, block.launchContext());
    } else {
      working = logits->dup('c');
    }
    if (tail.suppresses()) {
      helpers::suppressStopTokens(working, tail.suppressionConfig(), block.launchContext());
    }
    helpers::tokenSampleProbabilities(working, output, temperature, topK, topP, block.launchContext());
    MmulHelper::deleteTemporary(working);
    return sd::Status::OK;
  }

  helpers::tokenSampleProbabilities(logits, output, temperature, topK, topP, block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(token_sample_probabilities) {
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->setAllowedInputTypes(1, {INT32});
  getOpDescriptor()->setAllowedOutputTypes({FLOAT32});
  getOpDescriptor()->setShapeValueInputs({});
  // No generator read and no advance: the distribution is a pure function of the logits,
  // the mask and the parameters (the draw's uniforms belong to the sampling ops). DATA_MOVEMENT
  // like token_sample: the row composes the decode family's token-program stages.
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING);
}

DECLARE_SHAPE_FN(token_sample_probabilities) {
  auto inShape = inputShape->at(0);
  auto rank = shape::rank(inShape);

  const LongType vocabSize = shape::sizeAt(inShape, rank - 1);
  const LongType rows = rank <= 1 ? 1 : shape::sizeAt(inShape, 0);
  // [rows, vocabSize] C-ordered FLOAT32: one processed distribution row per sampled position
  // (the last sequence position of rank-3 logits).
  return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(
      FLOAT32, 'c', std::vector<LongType>{rows, vocabSize}));
}

}  // namespace ops
}  // namespace sd

#endif
