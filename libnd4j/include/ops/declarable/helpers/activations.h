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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.04.2018
//

#ifndef LIBND4J_ACTIVATIONS_H
#define LIBND4J_ACTIVATIONS_H
#include <ops/declarable/helpers/helpers.h>

#include <string>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

/**
 * prelu's alpha contract, shared by the op, its platform helpers and the graph emitters. Alpha has the input's
 * dimensions after the first, each shared axis set to 1: axes count from 1 (the input's dimension 1), and one <= 0
 * counts back from rank - 1. Alpha holds that many values in any shape and is reshaped to alphaShape in its own
 * ordering, then read right-aligned against the input. Returns an empty string when the arguments satisfy the
 * contract, else why they do not.
 */
SD_LIB_HIDDEN std::string preluAlphaShape(const std::vector<LongType>& inputShape,
                                          const std::vector<LongType>& sharedAxes, LongType alphaLength,
                                          std::vector<LongType>& alphaShape);

SD_LIB_HIDDEN void softMaxForVector(LaunchContext *context, NDArray&input, NDArray &output);

SD_LIB_HIDDEN void logSoftMaxForVector(LaunchContext *context, NDArray&input, NDArray &output);

SD_LIB_HIDDEN void softmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension);

SD_LIB_HIDDEN void logSoftmax(LaunchContext *context, NDArray *input, NDArray *output, const int dimension);

SD_LIB_HIDDEN void softmaxDerivative(LaunchContext *context, NDArray&input, NDArray &output,
                                     const int dimension);

/**
 * Backward of softmax (generic/nn/softmax.cpp's softmax_bp): dx = s * (dy -
 * sum_axis(s * dy)), where s is the forward-computed softmaxedOut (read, not
 * recomputed). gradO, softmaxedOut and gradI must share one storage dtype for
 * the dedicated per-row fast path (CPU); a dtype mismatch falls back to the
 * exact prior NDArray-composite computation.
 */
SD_LIB_HIDDEN void softmaxBp(LaunchContext *context, NDArray *gradO, NDArray *softmaxedOut, NDArray *gradI,
                             const int dimension);

/**
 * Backward of log_softmax (generic/nn/logSoftmax.cpp's log_softmax_bp): s =
 * softmax(input) is recomputed into gradI via the existing fused forward
 * softmax kernel, then gradI := gradO - s * sum_axis(gradO). The op's third
 * ("softmaxOut") operand is never read by native, matching the pre-existing
 * contract. gradO and gradI must share one storage dtype for the dedicated
 * per-row fast path (CPU); a dtype mismatch falls back to the exact prior
 * NDArray-composite computation.
 */
SD_LIB_HIDDEN void logSoftmaxBp(LaunchContext *context, NDArray *input, NDArray *gradO, NDArray *gradI,
                                const int dimension);

/**
 * output = input < 0 ? input * alpha : input, alpha already shaped by preluAlphaShape. The product runs in
 * AggregateType of the promoted (input, alpha) type and rounds once to the input's type, which the output shares.
 * Arbitrary strides; the output may alias the input.
 */
SD_LIB_HIDDEN void prelu(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *output);

/**
 * dLdI = input < 0 ? dLdO * alpha : dLdO, and dLdA sums dLdO * input over the negative inputs sharing each alpha
 * element. dLdO and dLdI have the input's shape and type, dLdA alpha's; the arithmetic and the sum run in the same
 * type as prelu.
 */
SD_LIB_HIDDEN void preluBP(LaunchContext *context, NDArray *input, NDArray *alpha, NDArray *dLdO,
                           NDArray *dLdI, NDArray *dLdA);

SD_LIB_HIDDEN void thresholdRelu(LaunchContext *context, NDArray *input, double threshold, NDArray *output);

SD_LIB_HIDDEN void thresholdReluDerivative(LaunchContext *context, NDArray *input, double threshold, NDArray *dLdO,
                                           NDArray *output);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_ACTIVATIONS_H
