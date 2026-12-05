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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 01.02.2018
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_log_softmax)

#include <ops/declarable/headers/nn.h>
#include <ops/declarable/helpers/activations.h>

namespace sd {
namespace ops {

DECLARE_TYPES(log_softmax) {
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING); getOpDescriptor()->setAllowedInputTypes({ALL_FLOATS})->setSameMode(true); }

CONFIGURABLE_OP_IMPL(log_softmax, 1, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto output = OUTPUT_VARIABLE(0);

  const int rank = input->rankOf();
  int dim = block.getIArguments()->size() > 0 ? INT_ARG(0) : rank - 1;
  // Normalize negative dimensions
  if (dim < 0) dim += rank;

  REQUIRE_TRUE(dim >= 0 && dim < rank, 0,
               "LOG_SOFTMAX OP: the value of input integer parameter (dimension) must be in range [0, %i), "
               "but got dimension = %i instead !",
               rank, dim);

  helpers::logSoftmax(block.launchContext(), input, output, dim);

  return sd::Status::OK;
}

DECLARE_TYPES(log_softmax_bp) {
  // FP8 (ADR-0166): x is ANY and no VALUE input; an FP8 x converts exactly to FLOAT32.
  getOpDescriptor()->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
  getOpDescriptor()->addTraits(OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD);
  getOpDescriptor()
      ->setAllowedInputTypes(0, {ALL_FLOATS, ALL_INTS, BOOL})
      ->setAllowedInputTypes(1, {ALL_FLOATS})
      ->setAllowedOutputTypes({ALL_FLOATS});
  // The gradient has the input's floating type (the output rule's floating type for any other input). The input and
  // gradO are converted to it before the body runs (ADR-0131), so the softmax and the products share that one type.
  getOpDescriptor()->setValueInputs({0, 1});
}

CONFIGURABLE_OP_IMPL(log_softmax_bp, 3, 1, true, 0, 0) {
  auto input = INPUT_VARIABLE(0);
  auto gradO = INPUT_VARIABLE(1);
  // softmaxOut (input 2) is never read: native recomputes s = softmax(input)
  // itself (see helpers::logSoftmaxBp), matching the pre-existing contract.
  auto gradI = OUTPUT_VARIABLE(0);
  const int rank = input->rankOf();
  int dim = block.getIArguments()->size() > 0 ? INT_ARG(0) : rank - 1;
  // Normalize negative dimensions
  if (dim < 0) dim += rank;

  REQUIRE_TRUE(dim >= 0 && dim < rank, 0,
               "LOG_SOFTMAX_BP OP: the value of input integer parameter (dimension) must be in range [0, %i), "
               "but got dimension = %i instead !",
               rank, dim);

  // gradI := gradO - s * sum_axis(gradO), s = softmax(input) recomputed.
  // Native CPU now folds the sum_axis(gradO) row reduction through the
  // declared softmaxRowBlock() tree (helpers/cpu/log_softmax_bp.cpp), native
  // CUDA keeps the unchanged NDArray-composite sequence
  // (helpers/cuda/log_softmax_bp.cu).
  helpers::logSoftmaxBp(block.launchContext(), input, gradO, gradI, dim);

  return sd::Status::OK;
}

}  // namespace ops
}  // namespace sd

#endif
