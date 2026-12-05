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
#include <execution/Threads.h>
#include <math/KernelMathConstants.h>
#include <math/templatemath.h>
#include <ops/ops.h>
#include <cmath>

namespace sd {
namespace ops {
namespace helpers {

// ─── SiLU and Mul (SwiGLU) ──────────────────────────────────────────────────

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_silu_and_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || \
    NOT_EXCLUDED(OP_fused_gemm_swiglu)
template <typename X, typename Y, typename Z>
static void siluAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i += increment) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X silu = simdOps::Swish<X>::op(gatePtr[gOffset], nullptr);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(silu) * u);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
}

void siluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          siluAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}
#endif

#if NOT_EXCLUDED(OP_swish_mul) || NOT_EXCLUDED(OP_fused_rms_norm_swiglu) || NOT_EXCLUDED(OP_fused_gemm_swiglu)
static bool siluAndMulBackwardDense(NDArray* array) {
    return array->ordering() == 'c' && shape::strideDescendingCAscendingF(array->shapeInfo());
}

template <typename X, typename D>
static void siluAndMulBackwardImpl(NDArray* gate, NDArray* up, NDArray* gradOut, NDArray* gradGate, NDArray* gradUp) {
    using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, D>::type>::type;
    const auto len = gradOut->lengthOf();
    const int rank = gradOut->rankOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<X>();
    const auto* dyPtr = gradOut->bufferAsT<D>();
    auto* dGatePtr = gradGate->bufferAsT<X>();
    auto* dUpPtr = gradUp->bufferAsT<X>();
    const auto* shapeOf = shape::shapeOf(gradOut->shapeInfo());
    const auto* gateStrides = shape::stride(gate->shapeInfo());
    const auto* upStrides = shape::stride(up->shapeInfo());
    const auto* dyStrides = shape::stride(gradOut->shapeInfo());
    const auto* dGateStrides = shape::stride(gradGate->shapeInfo());
    const auto* dUpStrides = shape::stride(gradUp->shapeInfo());
    const bool contiguous = siluAndMulBackwardDense(gate) && siluAndMulBackwardDense(up) &&
                            siluAndMulBackwardDense(gradOut) && siluAndMulBackwardDense(gradGate) &&
                            siluAndMulBackwardDense(gradUp);

    auto func = PRAGMA_THREADS_FOR {
        LongType coords[SD_MAX_RANK];
        for (auto i = start; i < stop; i += increment) {
            LongType gOffset = i, uOffset = i, dyOffset = i, dgOffset = i, duOffset = i;
            if (!contiguous) {
                // Every operand has gradOut's shape: one coordinate set, each operand's own strides.
                INDEX2COORDS(i, rank, shapeOf, coords);
                COORDS2INDEX(rank, gateStrides, coords, gOffset);
                COORDS2INDEX(rank, upStrides, coords, uOffset);
                COORDS2INDEX(rank, dyStrides, coords, dyOffset);
                COORDS2INDEX(rank, dGateStrides, coords, dgOffset);
                COORDS2INDEX(rank, dUpStrides, coords, duOffset);
            }
            // Read all three operands before storing; the gradients may alias them.
            AccT dGate, dUp;
            siluAndMulBackwardElement<AccT>(static_cast<AccT>(gatePtr[gOffset]), static_cast<AccT>(upPtr[uOffset]),
                                            static_cast<AccT>(dyPtr[dyOffset]), dGate, dUp);
            dGatePtr[dgOffset] = static_cast<X>(dGate);
            dUpPtr[duOffset] = static_cast<X>(dUp);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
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
    NDArray::preparePrimaryUse({gradGate, gradUp}, {gate, up, gradOut});
    BUILD_DOUBLE_SELECTOR(type, gradOut->dataType(), siluAndMulBackwardImpl, (gate, up, gradOut, gradGate, gradUp),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({gradGate, gradUp}, {gate, up, gradOut});
}
#endif

// ─── GELU and Mul (GEGLU) ───────────────────────────────────────────────────

// Both GELU variants follow the siluAndMul contract (helpers/activation_mul.h): gate, up and output keep their own
// floating types and layouts (any strides, exact elementwise aliasing), the activation runs in AggregateType<gate type>
// and is rounded to the gate's storage, and the product with up runs at the promoted accumulation type and rounds once
// at the store. Every operand is read before the output is stored.

// gelu(g) = 0.5 * g * (1 + erf(g / sqrt(2)))
template <typename X>
static X geluGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) +
                           sd::math::sd_erf<AccX, AccX>(g * static_cast<AccX>(0.7071067811865476))));
}

template <typename X, typename Y, typename Z>
static void geluAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i += increment) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X gelu = geluGateValue<X>(gatePtr[gOffset]);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
}

void geluAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}

// ─── GELU (tanh approx) and Mul ─────────────────────────────────────────────

// gelu_tanh(g) = 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))). Computed at AggregateType<gate type>, never
// narrowed below it: a DOUBLE gate stays double end to end (the SameDiff VJP differentiates in the graph's own dtype, so
// a float-narrowed forward fails a DOUBLE gradient check against its own finite differences). The constants are the
// double values of KernelMathConstants.h converted once to the accumulation type, as the CUDA kernel does.
template <typename X>
static X geluTanhGateValue(const X gate) {
    using AccX = typename simdOps::AggregateType<X>::type;
    const AccX g = static_cast<AccX>(gate);
    const AccX inner = static_cast<AccX>(math::kernel::kSqrtTwoOverPi) *
                       (g + static_cast<AccX>(math::kernel::kTanhGeluCubic) * g * g * g);
    return static_cast<X>(static_cast<AccX>(0.5) * g *
                          (static_cast<AccX>(1) + sd::math::sd_tanh<AccX, AccX>(inner)));
}

template <typename X, typename Y, typename Z>
static void geluTanhAndMulImpl(NDArray* gate, NDArray* up, NDArray* output) {
    using ComputeT = typename sd::math::promote_type3<X, Y, Z>::type;
    using AccT = typename simdOps::AggregateType<ComputeT>::type;
    const auto len = output->lengthOf();
    const auto* gatePtr = gate->bufferAsT<X>();
    const auto* upPtr = up->bufferAsT<Y>();
    auto* outPtr = output->bufferAsT<Z>();
    const auto* gateShape = gate->shapeInfo();
    const auto* upShape = up->shapeInfo();
    const auto* outShape = output->shapeInfo();
    const bool contiguous = gate->isSameShape(output) && up->isSameShape(output) &&
        gate->ordering() == 'c' && up->ordering() == 'c' && output->ordering() == 'c' &&
        shape::strideDescendingCAscendingF(gate->shapeInfo()) &&
        shape::strideDescendingCAscendingF(up->shapeInfo()) &&
        shape::strideDescendingCAscendingF(output->shapeInfo());

    auto func = PRAGMA_THREADS_FOR {
        for (auto i = start; i < stop; i += increment) {
            const auto gOffset = contiguous ? i : shape::subArrayIndex(i, outShape, gateShape);
            const auto uOffset = contiguous ? i : shape::subArrayIndex(i, outShape, upShape);
            const auto zOffset = contiguous ? i : shape::subArrayIndex(i, outShape, outShape);
            // Read both operands before storing, including gate == up == output.
            const X gelu = geluTanhGateValue<X>(gatePtr[gOffset]);
            const AccT u = static_cast<AccT>(upPtr[uOffset]);
            outPtr[zOffset] = static_cast<Z>(static_cast<AccT>(gelu) * u);
        }
    };
    samediff::Threads::parallel_for(func, 0, len);
}

void geluTanhAndMul(LaunchContext* context, NDArray* gate, NDArray* up, NDArray* output) {
    if (output->isEmpty()) return;
    NDArray::preparePrimaryUse({output}, {gate, up});
    BUILD_TRIPLE_SELECTOR(gate->dataType(), up->dataType(), output->dataType(),
                          geluTanhAndMulImpl, (gate, up, output),
                          SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);
    NDArray::registerPrimaryUse({output}, {gate, up});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
