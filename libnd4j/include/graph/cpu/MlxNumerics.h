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

#ifndef LIBND4J_MLX_NUMERICS_H
#define LIBND4J_MLX_NUMERICS_H

#include <config.h>

#if HAVE_MLX

#include <mlx/mlx.h>

#include <stdexcept>
#include <string>

namespace sd {
namespace graph {
namespace mlxnumerics {

/**
 * The MLX numerics this process holds are not the ones the lane requires. The message names the knobs involved
 * (MLX_ENABLE_TF32, ND4J_MLX_TF32 / Environment.mlxTf32Enabled) and what the process has to do about it.
 */
class NumericsError : public std::runtime_error {
 public:
  explicit NumericsError(const std::string& message) : std::runtime_error(message) {}
};

/**
 * Applies the numerics MLX takes from its process environment and proves the process holds them (ADR-0184
 * decision 5: a translation sets every numeric knob its vendor exposes, and TF32 is on only by the user's explicit
 * opt-in).
 *
 * MLX has one such knob, MLX_ENABLE_TF32. It is read once, the first time an f32 contraction is evaluated
 * (mlx/utils.h env::enable_tf32), it defaults to ON, and it routes a float32 GEMM to the CUDA backend's
 * CUBLAS_COMPUTE_32F_FAST_TF32 and to the Metal backend's tensor-op path. The first call writes
 * Environment dsp().mlxTf32Enabled() (default false) into the variable unless the process environment already
 * carries one, then evaluates a float32 matmul on `stream` whose every partial sum is exact: any correct float32
 * GEMM returns it exactly, so a result that differs means MLX holds a reduced-precision contraction. When TF32 is
 * not requested that is a NumericsError, never a silent run. Every later call only checks that the option still
 * equals the value the process was latched with.
 *
 * Every stream the lane evaluates on comes from MlxGraphBackend.cpp's mlxStreamForDevice, which calls this with the
 * stream it returns, so the first call precedes the first evaluation of any MLX graph, the lane's one mx::matmul
 * included.
 *
 * Thread-safe: concurrent first calls serialize, and the loser sees the winner's latch. A NumericsError from the
 * probe is remembered and raised by every later call: the process may be running TF32 and cannot be repaired.
 */
void ensureConfigured(const mlx::core::Stream& stream);

}  // namespace mlxnumerics
}  // namespace graph
}  // namespace sd

#endif  // HAVE_MLX
#endif  // LIBND4J_MLX_NUMERICS_H
