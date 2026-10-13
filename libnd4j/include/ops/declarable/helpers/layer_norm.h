/* ******************************************************************************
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

#ifndef LIBND4J_LAYER_NORM_H
#define LIBND4J_LAYER_NORM_H

#include <ops/declarable/helpers/helpers.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Layer normalization over the trailing axis, shared by layer_norm's fused path
 * and fused_layer_norm:
 *   output = (input - mean) / sqrt(var + epsilon) * gain [+ bias]
 * with a two-pass mean and centered variance per row.
 *
 * Rows are the logical leading coordinates; every operand may be an arbitrary
 * view (each is addressed through its own shape and strides). output has the
 * input's shape and dtype and may alias input. gain and bias are rank-1 of the
 * trailing length in any floating dtype; bias may be nullptr.
 *
 * CUDA accumulates in float (double for double input); its arithmetic is the
 * contract the Triton layer_norm emitter replays bit-exactly. CPU accumulates
 * in double.
 *
 * @param axis    Must be exactly {rank - 1}
 * @param epsilon Added to the variance, carried in the accumulator type
 */
SD_LIB_HIDDEN void layerNorm(
    NDArray* input,
    NDArray* gain,
    NDArray* bias,
    NDArray* output,
    const std::vector<LongType>& axis,
    double epsilon,
    LaunchContext* context);

/**
 * Backward pass of layerNorm over the trailing axis. With
 *   xhat = (x - mean) * invStd and a = gradOut * gain,
 *   gradInput = invStd * (a - mean(a) - xhat * mean(a * xhat))
 *   gradGain  = sum over rows of gradOut * xhat
 *   gradBias  = sum over rows of gradOut      (skipped when gradBias is nullptr)
 * The parameter gradients are summed in a fixed order, so results are
 * deterministic run to run. gradInput has the input's shape and dtype;
 * gradGain/gradBias have the gain's length in any floating dtype. Operands may
 * be arbitrary views.
 */
SD_LIB_HIDDEN void layerNormBackward(
    NDArray* input,
    NDArray* gain,
    NDArray* gradOut,
    NDArray* gradInput,
    NDArray* gradGain,
    NDArray* gradBias,
    double epsilon,
    LaunchContext* context);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_LAYER_NORM_H
