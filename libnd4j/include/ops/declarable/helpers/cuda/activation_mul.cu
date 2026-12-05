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

#include <ops/declarable/helpers/activation_mul.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math/KernelMathConstants.h>
#include <ops/ops.h>

#include "execution/cuda/LaunchDims.h"

namespace sd {
namespace ops {
namespace helpers {

// ─── SiLU and Mul (SwiGLU) CUDA kernel ──────────────────────────────────────


#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_gemm_swiglu)
template <typename X, typename Y, typename Z>
static SD_KERNEL void siluAndMulKernel(const X* gate, const Y* up, Z* output,
                                       const LongType* gateShape, const LongType* upShape,
                                       const LongType* outShape, const LongType len,
                                       const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
        const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
        const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
        const X silu = simdOps::Swish<X>::op(gate[gOffset], nullptr);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(silu) * u);
    }
}

template <typename X, typename Y, typename Z>
static void siluAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    // Reuse the framework's elementwise-pair launch policy; no shared scratch.
    const auto dims = getLaunchDims("pairwiseTransforms");
    if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
        THROW_EXCEPTION("siluAndMul: invalid pairwiseTransforms launch dimensions");
    const auto* gateShape = gate->specialShapeInfo();
    const auto* upShape = up->specialShapeInfo();
    const auto* outShape = output->specialShapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());
    siluAndMulKernel<X, Y, Z><<<dims.x, dims.y, 0, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()),
        reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()),
        gateShape, upShape, outShape, output->lengthOf(), contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("siluAndMulKernel failed");
}

void siluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          siluAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}
#endif

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_gemm_swiglu)
// The gradients may alias gate, up or gradOut element for element: no restrict qualifiers.
template <typename X, typename D>
static SD_KERNEL void siluAndMulBackwardKernel(const X* gate, const X* up, const D* gradOut, X* gradGate, X* gradUp,
                                               const LongType* gateShape, const LongType* upShape,
                                               const LongType* dyShape, const LongType* dGateShape,
                                               const LongType* dUpShape, const LongType len, const bool contiguous) {
    using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, D>::type>::type;
    const int rank = shape::rank(dyShape);
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = first; i < len; i += stride) {
        LongType gOffset = i, uOffset = i, dyOffset = i, dgOffset = i, duOffset = i;
        if (!contiguous) {
            // Every operand has gradOut's shape: one coordinate set, each operand's own strides.
            LongType coords[SD_MAX_RANK];
            INDEX2COORDS(i, rank, shape::shapeOf(dyShape), coords);
            COORDS2INDEX(rank, shape::stride(gateShape), coords, gOffset);
            COORDS2INDEX(rank, shape::stride(upShape), coords, uOffset);
            COORDS2INDEX(rank, shape::stride(dyShape), coords, dyOffset);
            COORDS2INDEX(rank, shape::stride(dGateShape), coords, dgOffset);
            COORDS2INDEX(rank, shape::stride(dUpShape), coords, duOffset);
        }
        AccT dGate, dUp;
        siluAndMulBackwardElement<AccT>(static_cast<AccT>(gate[gOffset]), static_cast<AccT>(up[uOffset]),
                                        static_cast<AccT>(gradOut[dyOffset]), dGate, dUp);
        gradGate[dgOffset] = static_cast<X>(dGate);
        gradUp[duOffset] = static_cast<X>(dUp);
    }
}

static bool siluAndMulBackwardDense(NDArray* array) {
    return array->ordering() == 'c' && shape::strideDescendingCAscendingF(array->shapeInfo());
}

template <typename X, typename D>
static void siluAndMulBackwardLauncher(NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate,
                                       NDArray* gradUp, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto dims = getLaunchDims("pairwiseTransforms");
    if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
        THROW_EXCEPTION("siluAndMulBackward: invalid pairwiseTransforms launch dimensions");
    const bool contiguous = siluAndMulBackwardDense(gate) && siluAndMulBackwardDense(up) &&
                            siluAndMulBackwardDense(gradOut) && siluAndMulBackwardDense(gradGate) &&
                            siluAndMulBackwardDense(gradUp);
    siluAndMulBackwardKernel<X, D><<<dims.x, dims.y, 0, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const X*>(up->specialBuffer()),
        reinterpret_cast<const D*>(gradOut->specialBuffer()), reinterpret_cast<X*>(gradGate->specialBuffer()),
        reinterpret_cast<X*>(gradUp->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        gradOut->specialShapeInfo(), gradGate->specialShapeInfo(), gradUp->specialShapeInfo(), gradOut->lengthOf(),
        contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("siluAndMulBackwardKernel failed");
}

void siluAndMulBackward(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate,
                        NDArray* gradUp) {
    if (!gate->isSameShape(gradOut) || !up->isSameShape(gradOut) || !gradGate->isSameShape(gradOut) ||
        !gradUp->isSameShape(gradOut))
        THROW_EXCEPTION("siluAndMulBackward: every operand must have gradOut's shape");
    const DataType type = gate->dataType();
    if (up->dataType() != type || gradGate->dataType() != type || gradUp->dataType() != type)
        THROW_EXCEPTION("siluAndMulBackward: gate, up, gradGate and gradUp must share one dtype");
    if (gradOut->isEmpty()) return;
    NDArray::prepareSpecialUse({gradGate, gradUp}, {gate, up, gradOut});
    BUILD_DOUBLE_SELECTOR(type, gradOut->dataType(), siluAndMulBackwardLauncher,
                          (gate, up, gradOut, gradGate, gradUp, context), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({gradGate, gradUp}, {gate, up, gradOut});
}
#endif

// ─── GELU and Mul (GEGLU) CUDA kernel ───────────────────────────────────────

// Named launch dims of geluAndMul / geluTanhAndMul: registry key "activation_mul" (both kernels grid-stride, so GRID is a real
// cap, default 65535 == the former `if (gridSize > 65535) gridSize = 65535`; BLOCK = threads per block, <= 256 because both
// kernels are compiled with __launch_bounds__(256, 2); SHARED = unused dynamic bytes). Called by the public entries before
// their bracket opens and again by the launchers.
static dim3 activationMulDims(LongType len) {
    const dim3 dims = getGridStrideLaunchDims("activation_mul", len);
    if (dims.y > 256) {
        THROW_EXCEPTION("activation_mul: BLOCK_SIZE_ACTIVATION_MUL must be <= 256 (kernel __launch_bounds__)");
    }
    return dims;
}

// Both GELU variants follow the siluAndMul contract (helpers/activation_mul.h): gate, up and output keep their own
// floating types and layouts (any strides, exact elementwise aliasing), the activation runs in AggregateType<gate type>
// and is rounded to the gate's storage, and the product with up runs at the promoted accumulation type and rounds once
// at the store. Every operand is read before the output is stored.

// gelu(g) = 0.5 * g * (1 + erf(g / sqrt(2)))
template <typename X>
SD_DEVICE SD_INLINE X geluGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) +
                           sd::math::sd_erf<AccX, AccX>(g * static_cast<AccX>(0.7071067811865476))));
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 2) void geluAndMulKernel(const X* gate, const Y* up, Z* output,
                                        const LongType* gateShape, const LongType* upShape,
                                        const LongType* outShape, const LongType len,
                                        const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;

    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
        const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
        const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
        const X gelu = geluGateValue<X>(gate[gOffset]);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
    }
}

template <typename X, typename Y, typename Z>
static void geluAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto len = output->lengthOf();

    const dim3 dims = activationMulDims(len);
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    geluAndMulKernel<X, Y, Z><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        output->specialShapeInfo(), len, contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("geluAndMulKernel failed");
}

void geluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    // The geometry is validated before the bracket opens.
    (void)activationMulDims(output->lengthOf());
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}

// ─── GELU (tanh approx) and Mul CUDA kernel ─────────────────────────────────

// gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))). Computed at AggregateType<gate type>, never
// narrowed below it: a DOUBLE gate stays double end to end (the SameDiff VJP differentiates in the graph's own dtype, so
// a float-narrowed forward fails a DOUBLE gradient check against its own finite differences). The constants are the
// double values of KernelMathConstants.h converted once to the accumulation type, as the CPU helper does.
template <typename X>
SD_DEVICE SD_INLINE X geluTanhGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    const AccX inner = static_cast<AccX>(math::kernel::kSqrtTwoOverPi) *
                       (g + static_cast<AccX>(math::kernel::kTanhGeluCubic) * g * g * g);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) + sd::math::sd_tanh<AccX, AccX>(inner)));
}

template <typename X, typename Y, typename Z>
static SD_KERNEL __launch_bounds__(256, 2) void geluTanhAndMulKernel(const X* gate, const Y* up, Z* output,
                                            const LongType* gateShape, const LongType* upShape,
                                            const LongType* outShape, const LongType len,
                                            const bool contiguous) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;

    for (LongType i = first; i < len; i += stride) {
        const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
        const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
        const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
        const X gelu = geluTanhGateValue<X>(gate[gOffset]);
        const AccT u = static_cast<AccT>(up[uOffset]);
        output[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
    }
}

template <typename X, typename Y, typename Z>
static void geluTanhAndMulLauncher(NDArray* gate, NDArray* up, NDArray* output, LaunchContext* context) {
    auto stream = context->getCudaStream();
    const auto len = output->lengthOf();

    const dim3 dims = activationMulDims(len);
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    geluTanhAndMulKernel<X, Y, Z><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const X*>(gate->specialBuffer()), reinterpret_cast<const Y*>(up->specialBuffer()),
        reinterpret_cast<Z*>(output->specialBuffer()), gate->specialShapeInfo(), up->specialShapeInfo(),
        output->specialShapeInfo(), len, contiguous);
    if (!DebugHelper::streamIsBeingCaptured(stream))
        DebugHelper::checkGlobalErrorCode("geluTanhAndMulKernel failed");
}

void geluTanhAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    // The geometry is validated before the bracket opens.
    (void)activationMulDims(output->lengthOf());
    NDArray::prepareSpecialUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluTanhAndMulLauncher, (gate, up, output, context),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerSpecialUse({output}, {gate, up});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
