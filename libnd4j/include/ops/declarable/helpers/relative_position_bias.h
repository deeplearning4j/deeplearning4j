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

//
// @author Eclipse Deeplearning4j
//
// Relative Position Bias for attention mechanisms (Swin, SAM, T5, ALiBi)
//

#ifndef LIBND4J_HELPERS_RELATIVE_POSITION_BIAS_H
#define LIBND4J_HELPERS_RELATIVE_POSITION_BIAS_H

#include <array/NDArray.h>
#include <graph/Context.h>
#include <ops/declarable/helpers/helpers.h>

#include <cmath>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

/**
 * @brief Compute relative position bias for attention
 *
 * Supports two modes:
 * 1. Learned bias (Swin/SAM style): looks up bias values from a learned table
 * 2. ALiBi: element (h, i, j) of the [num_heads, seq_len, seq_len] output stores
 *    T(double(slope[h]) * (j - i)), evaluated in double, with the slopes of alibiSlopes
 *
 * @param context Launch context for execution
 * @param biasTable Learned bias table [num_relative_positions, num_heads] (for learned mode)
 *                  or sequence length tensor (for ALiBi mode)
 * @param relativePositionIndex Precomputed relative position index [window_size^2, window_size^2] (optional)
 * @param output Output bias tensor [num_heads, seq_len, seq_len] or [num_heads, window_size^2, window_size^2]
 * @param numHeads Number of attention heads
 * @param windowSize Window size for 2D position encoding (ignored in ALiBi mode)
 * @param useAlibi Whether to use ALiBi mode
 */
SD_LIB_HIDDEN void relativePositionBias(sd::LaunchContext* context,
                                         NDArray* biasTable,
                                         NDArray* relativePositionIndex,
                                         NDArray* output,
                                         int numHeads,
                                         int windowSize,
                                         bool useAlibi);

/**
 * @brief apply_alibi: the [batch, heads, seq, kv] scores plus the ALiBi bias of numHeads heads
 *
 * Over the logical (C-order) index of the scores, row r = index / (seq * kv) takes head r % numHeads
 * while r < batch * numHeads, and its element (sq, sk) stores
 * T(double(score) + double(-slope[r % numHeads]) * |sq - sk|), evaluated in double, with the slopes of
 * alibiSlopes. Rows at or past batch * numHeads hold the score unchanged. This is the positionBiasProgram
 * of the apply_alibi KernelSpec row (graph/kernelspec/RotationContract.h). Scores and output have one
 * shape and one dtype, and each is read and written through its own strides.
 *
 * @param numHeads Head count in [0, scores->sizeAt(1)]
 */
SD_LIB_HIDDEN void applyAlibi(sd::LaunchContext* context, NDArray* scores, NDArray* output, sd::LongType numHeads);

/**
 * @brief The ALiBi slope of every head h in [0, numHeads)
 *
 * base = powf(2, -8 / numHeads) in FLOAT32 and slope[h] = (float)std::pow(base, h + 1): the power is taken in
 * double (std::pow(float, int) is the double overload) and narrowed to FLOAT32 once. apply_alibi and the ALiBi
 * mode of relative_position_bias both bias with these slopes, on every backend: the CPU and CUDA helpers
 * compute them here on the host and the CUDA kernels read them from device memory.
 */
SD_INLINE std::vector<float> alibiSlopes(sd::LongType numHeads) {
  std::vector<float> slopes;
  if (numHeads <= 0) return slopes;
  slopes.resize(static_cast<size_t>(numHeads));
  const float base = std::pow(2.0f, -8.0f / static_cast<float>(numHeads));
  for (sd::LongType h = 0; h < numHeads; ++h) {
    slopes[static_cast<size_t>(h)] =
        static_cast<float>(std::pow(static_cast<double>(base), static_cast<double>(h + 1)));
  }
  return slopes;
}

/**
 * @brief The value of one ALiBi-biased element before it is narrowed to its storage type
 *
 * base + double(coefficient) * distance, evaluated in double, where distance is |sq - sk| when symmetric and
 * sk - sq otherwise. apply_alibi passes the score, -slope and symmetric; relative_position_bias passes 0, the
 * slope and the signed distance.
 */
SD_INLINE SD_HOST_DEVICE double alibiBiasedValue(double base, float coefficient, sd::LongType sq, sd::LongType sk,
                                                 bool symmetric) {
  const double query = static_cast<double>(sq);
  const double key = static_cast<double>(sk);
  const double distance = symmetric ? (query >= key ? query - key : key - query) : key - query;
  return base + static_cast<double>(coefficient) * distance;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_RELATIVE_POSITION_BIAS_H
