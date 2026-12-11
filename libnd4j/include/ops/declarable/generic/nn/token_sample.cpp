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
#if NOT_EXCLUDED(OP_token_sample)

#include <helpers/MmulHelper.h>
#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/token_sample.h>

#include <memory>

namespace sd {
namespace ops {

CUSTOM_OP_IMPL(token_sample, 1, 1, false, 0, 0) {
  auto logits = INPUT_VARIABLE(0);
  auto tokenMask = block.width() > 1 ? INPUT_VARIABLE(1) : nullptr;
  auto output = OUTPUT_VARIABLE(0);

  auto rank = logits->rankOf();
  REQUIRE_TRUE(rank >= 1 && rank <= 3, 0,
               "token_sample: input must be rank 1, 2, or 3, got %d", rank);

  // Optional input 1: the INT32 token allow-bitmask (helpers::resolveTokenSampleMask). A column
  // whose bit is clear reads as the dtype sentinel inside the sampling kernels -- the same pick
  // as sampling a masked copy, with no copy and no extra launch.
  sd::LongType maskRows = 1;
  sd::LongType maskVocab = 0;
  helpers::tokenSampleRowsAndVocab(logits, maskRows, maskVocab);
  helpers::TokenSampleMaskLayout maskLayout;
  const char* maskError = "";
  const bool maskWellFormed = helpers::resolveTokenSampleMask(tokenMask, maskRows, maskVocab, maskLayout, &maskError);
  REQUIRE_TRUE(maskWellFormed, 0, "token_sample: %s", maskError);

  double temperature = block.getTArguments()->size() > 0 ? T_ARG(0) : 0.0;
  double topP = block.getTArguments()->size() > 1 ? T_ARG(1) : 0.0;
  int topK = block.getIArguments()->size() > 0 ? INT_ARG(0) : 0;
  LongType seed = block.getIArguments()->size() > 1 ? INT_ARG(1) : 0;

  // Optional decode-policy IArg tail after [topK, seed]: [minNewTokens, generatedOffset,
  // stopCount, stopIds...]. While its gate is open the stop ids are masked (pipeline stage 1,
  // tokenSamplePolicy's suppressStopTokens) before sampling. The op's input is never written:
  // the suppression lands in a device-side working copy, made only on a suppressing step.
  helpers::TokenSamplePolicyTail tail;
  const char* tailError = "";
  const bool tailWellFormed =
      helpers::parseTokenSamplePolicyTail(*block.getIArguments(), 2, tail, &tailError);
  REQUIRE_TRUE(tailWellFormed, 0, "token_sample: %s", tailError);
  if (tail.suppresses()) {
    // NDArray::dup returns a caller-owned copy on the logits' device; suppressStopTokens writes
    // only its last-position stop columns (any layout, any stop-id count, on every backend).
    // The sampling kernels read the working copy and the op's stream is still running them when this body returns, so
    // it is retired through MmulHelper::deleteTemporary: the destructor of the std::unique_ptr it replaces freed its
    // storage by a plain delete, under them.
    NDArray* working = logits->dup('c');
    helpers::suppressStopTokens(working, tail.suppressionConfig(), block.launchContext());
    helpers::tokenSampleMasked(working, output, tokenMask, temperature, topK, topP, seed,
                               block.randomGenerator(), block.launchContext());
    MmulHelper::deleteTemporary(working);
    return sd::Status::OK;
  }

  // A seed <= 0 draws its root from the context's generator and advances it (ADR 0126).
  helpers::tokenSampleMasked(logits, output, tokenMask, temperature, topK, topP, seed, block.randomGenerator(),
                             block.launchContext());

  return sd::Status::OK;
}

DECLARE_TYPES(token_sample) {
  getOpDescriptor()->setAllowedInputTypes(0, {ALL_FLOATS});
  getOpDescriptor()->setAllowedInputTypes(1, {INT32});
  getOpDescriptor()->setAllowedOutputTypes({INT64});
  // Output shape depends solely on inputShape[0]; never sync logits to host during shape calc.
  getOpDescriptor()->setShapeValueInputs({});
  // STATEFUL: an unseeded draw consumes the context generator (ADR 0126).
  getOpDescriptor()->addTraits(OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING | OP_TRAIT_STATEFUL);
}

DECLARE_SHAPE_FN(token_sample) {
  auto inShape = inputShape->at(0);
  auto rank = shape::rank(inShape);

  if (rank == 1) {
    // [vocabSize] -> scalar
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(INT64));
  } else if (rank == 2) {
    // [batch, vocabSize] -> [batch]
    auto batch = shape::sizeAt(inShape, static_cast<LongType>(0));
    return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(batch, INT64));
  } else {
    // [batch, seqLen, vocabSize] -> [batch]
    auto batch = shape::sizeAt(inShape, static_cast<LongType>(0));
    return SHAPELIST(ConstantShapeHelper::getInstance().vectorShapeInfo(batch, INT64));
  }
}

}  // namespace ops
}  // namespace sd

#endif
