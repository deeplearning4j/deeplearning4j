/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#ifndef LIBND4J_HELPERS_ACTIVATION_MUL_H
#define LIBND4J_HELPERS_ACTIVATION_MUL_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>
#include <math/templatemath.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Fused SiLU (Swish) and element-wise multiply.
 *
 * Computes: output = silu(gate) * up = (gate * sigmoid(gate)) * up
 *
 * This is the core computation in the MLP block of LLaMA, Qwen, Gemma,
 * Mistral, and other SwiGLU-based architectures. Fusing the activation
 * with the multiply saves a global memory round-trip.
 * SiLU computes in AggregateType<gate dtype> and rounds to gate storage
 * before the promoted multiply. Input/output floating dtypes are independent.
 * The caller validates broadcast compatibility. Arbitrary strides and exact
 * elementwise input/output aliases are supported; no pointers are restrict.
 *
 * @param gate    gate projection output, broadcast-compatible with output
 * @param up      up projection output, broadcast-compatible with output
 * @param output  result (shape and dtype chosen by the calling op)
 */
#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_gemm_swiglu)
SD_LIB_HIDDEN void siluAndMul(LaunchContext* context,
                               NDArray* gate, NDArray* up, NDArray* output);
#endif

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_gemm_swiglu)
/**
 * Backward of siluAndMul. With s = sigmoid(gate):
 *
 *   gradUp   = gradOut * gate * s
 *   gradGate = gradOut * up * s * (1 + gate * (1 - s))
 *
 * Every operand has gradOut's shape. gate, up, gradGate and gradUp share one
 * floating dtype; gradOut may be any floating dtype. The arithmetic runs in
 * AggregateType of the promoted pair and rounds once at each store. Arbitrary
 * strides are supported, and gradGate/gradUp may alias gate, up or gradOut
 * element for element: each element is read before it is written.
 *
 * @param gate     the forward's gate input
 * @param up       the forward's up input
 * @param gradOut  gradient of the forward's output
 * @param gradGate result: gradient of gate
 * @param gradUp   result: gradient of up
 */
SD_LIB_HIDDEN void siluAndMulBackward(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* gradOut,
                                      NDArray* gradGate, NDArray* gradUp);

// One element of siluAndMulBackward, shared by the CPU and CUDA loops.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE void siluAndMulBackwardElement(AccT gate, AccT up, AccT gradOut, AccT& gradGate,
                                                        AccT& gradUp) {
  const AccT s = sd::math::sd_sigmoid<AccT, AccT>(gate);
  gradUp = gradOut * gate * s;
  gradGate = gradOut * up * s * (AccT(1) + gate * (AccT(1) - s));
}
#endif

/**
 * Fused GELU and element-wise multiply.
 *
 * Computes: output = gelu(gate) * up
 *
 * Uses the exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
 *
 * Used in GPT-NeoX, Phi, and other GEGLU-based architectures.
 *
 * @param gate    [batch, ..., dim] gate projection output
 * @param up      [batch, ..., dim] up projection output (same shape as gate)
 * @param output  [batch, ..., dim] result
 */
SD_LIB_HIDDEN void geluAndMul(LaunchContext* context,
                               NDArray* gate, NDArray* up, NDArray* output);

/**
 * Fused GELU (tanh approximation) and element-wise multiply.
 *
 * Computes: output = gelu_tanh(gate) * up
 *
 * Uses the tanh approximation:
 *   gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * @param gate    [batch, ..., dim] gate projection output
 * @param up      [batch, ..., dim] up projection output (same shape as gate)
 * @param output  [batch, ..., dim] result
 */
SD_LIB_HIDDEN void geluTanhAndMul(LaunchContext* context,
                                   NDArray* gate, NDArray* up, NDArray* output);

#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
/**
 * Single-kernel decode fast path for fused_gemm_swiglu:
 *   output = silu(x_eff @ wGate) * (x_eff @ wUp)
 * when M == 1 and weights are row-major HALF/BFLOAT16. When skip and gamma are
 * non-null, computes hidden = x + skip (optionally written to hiddenOut) and
 * x_eff = rmsNorm(hidden, gamma, epsilon) inline in shared memory before the
 * dual-projection GEMV + SwiGLU. Returns true if executed, false if the caller
 * should fall back to the general path.
 */
SD_LIB_HIDDEN bool tryFusedGemvSwiGLU(LaunchContext* context,
                                       NDArray* x, NDArray* wGate, NDArray* wUp, NDArray* output,
                                       NDArray* skip = nullptr, NDArray* gamma = nullptr,
                                       NDArray* hiddenOut = nullptr, double epsilon = 1e-5);

/**
 * Bit-exact M-independent SERIAL_FMA fused GEMM + SwiGLU fast path for transposeB=true
 * (K-contiguous [N, K] HALF/BFLOAT16 weights) across ANY M >= 1 (Greedy M=1, MTP verify
 * M=2..8, and Prefill M>8):
 *   output = silu(x_eff @ wGate^T) * (x_eff @ wUp^T)
 * with strictly ascending k = 0..K-1 FP32 FMA accumulation, storage rounding matching
 * Mmul(SERIAL_FMA, FLOAT) -> Cast(T) -> SwishMul(T), and optional fused SkipRMSNorm
 * prologue (skip + gamma, optional hiddenOut). Returns true if executed, false to fall back.
 */
SD_LIB_HIDDEN bool tryFusedGemmSwiGLUSerialFma(LaunchContext* context,
                                               NDArray* x, NDArray* wGate, NDArray* wUp, NDArray* output,
                                               NDArray* skip = nullptr, NDArray* gamma = nullptr,
                                               NDArray* hiddenOut = nullptr, double epsilon = 1e-5);
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_ACTIVATION_MUL_H
