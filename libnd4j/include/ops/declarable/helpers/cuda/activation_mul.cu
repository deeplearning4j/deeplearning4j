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
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math/KernelMathConstants.h>
#include <ops/ops.h>

#include <algorithm>
#include <cstdint>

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

#if NOT_EXCLUDED(OP_fused_gemm_swiglu)
namespace {

constexpr unsigned int kFusedSwiGLUWarpSize = 32u;
constexpr int kFusedSwiGLUStagedLoads = 4;

template <typename W>
struct FusedSwiGLUVec2Unpack {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw);
};

#ifdef HAS_FLOAT16
template <>
struct FusedSwiGLUVec2Unpack<float16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
        return __half22float2(h2);
    }
};
#endif

#ifdef HAS_BFLOAT16
template <>
struct FusedSwiGLUVec2Unpack<bfloat16> {
    static SD_DEVICE SD_INLINE float2 unpack(uint32_t raw) {
        return make_float2(__uint_as_float((raw & 0xFFFFu) << 16),
                           __uint_as_float(raw & 0xFFFF0000u));
    }
};
#endif

template <typename X>
static SD_DEVICE SD_INLINE float fusedSwiGLULoadX(const X* p) {
    if constexpr (std::is_same<X, float>::value) {
        return __ldg(p);
    }
#ifdef HAS_FLOAT16
    else if constexpr (std::is_same<X, float16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(p));
        return __half2float(*reinterpret_cast<const __half*>(&raw));
    }
#endif
#ifdef HAS_BFLOAT16
    else if constexpr (std::is_same<X, bfloat16>::value) {
        const unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(p));
        return __uint_as_float(static_cast<unsigned int>(raw) << 16);
    }
#endif
    else {
        return static_cast<float>(*p);
    }
}

static SD_DEVICE SD_INLINE float4 fusedSwiGLULoadSplitPartial4(const float4* p) {
#if defined(__CUDA_ARCH__)
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

static SD_DEVICE SD_INLINE bool fusedSwiGLUArriveTicketWarp0(unsigned int* __restrict__ tickets,
                                                             unsigned int tile, int splitK) {
    __syncwarp(0xffffffffu);
    int isLast = 0;
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int ticket;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(tickets + tile)
                     : "memory");
        isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
        if (isLast) {
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            tickets[tile] = 0u;
        }
#else
        __threadfence();
        const unsigned int ticket = atomicAdd(tickets + tile, 1u);
        isLast = (ticket == static_cast<unsigned int>(splitK - 1)) ? 1 : 0;
        if (isLast) {
            tickets[tile] = 0u;
        }
#endif
    }
    __syncwarp(0xffffffffu);
    return __shfl_sync(0xffffffffu, isLast, 0) != 0;
}

template <typename Y>
static SD_DEVICE SD_INLINE void storeFusedSwiGLUPair(Y* __restrict__ y, LongType row0,
                                                     float g0, float g1, float u0, float u1) {
    // Match siluAndMulKernel exactly: Swish rounds to Y storage once, then multiplies in float.
    const Y g0y = static_cast<Y>(g0);
    const Y g1y = static_cast<Y>(g1);
    const Y u0y = static_cast<Y>(u0);
    const Y u1y = static_cast<Y>(u1);
    const Y s0 = simdOps::Swish<Y>::op(g0y, nullptr);
    const Y s1 = simdOps::Swish<Y>::op(g1y, nullptr);
    y[row0]     = static_cast<Y>(static_cast<float>(s0) * static_cast<float>(u0y));
    y[row0 + 1] = static_cast<Y>(static_cast<float>(s1) * static_cast<float>(u1y));
}

// Single-kernel decode SwiGLU GEMV: y = silu(x @ wGate) * (x @ wUp) for M == 1,
// row-major [K, N] HALF/BFLOAT16 weights, deterministic Split-K with release/acquire
static SD_DEVICE SD_INLINE float fusedSwiGLULoadSplitFloat(const float* __restrict__ ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <typename X>
static SD_DEVICE SD_INLINE float fusedSwiGLUSkipRmsPrologue(
    const X* __restrict__ x, const X* __restrict__ skip, const X* __restrict__ gamma,
    X* __restrict__ hiddenOut, float* __restrict__ sNormX, float* __restrict__ sRed,
    LongType K, LongType gammaStride, float epsilon, bool writeHidden) {
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int nThreads = blockDim.x * blockDim.y;
    float sumSq = 0.0f;
    for (LongType k = tid; k < K; k += nThreads) {
        const float h = static_cast<float>(x[k]) + static_cast<float>(skip[k]);
        sumSq += h * h;
        sNormX[k] = h * static_cast<float>(gamma[k * gammaStride]);
        if (writeHidden && hiddenOut != nullptr) {
            hiddenOut[k] = static_cast<X>(h);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
    }
    if (threadIdx.x == 0) {
        sRed[threadIdx.y] = sumSq;
    }
    __syncthreads();
    float invRms = 1.0f;
    if (threadIdx.y == 0) {
        if (threadIdx.x == 0) {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.y; ++w) {
                total += sRed[w];
            }
            invRms = rsqrtf(total / static_cast<float>(K) + epsilon);
        }
        invRms = __shfl_sync(0xffffffffu, invRms, 0);
    }
    return invRms;
}

// atomic ticket (reuses the exact split-K geometry of mixedGemvColumnVec2SplitKernel
// while reading x once for both projections and eliminating the separate swish_mul launch).
template <typename W, typename X, typename Y, bool HasSkipRms>
static SD_KERNEL void fusedGemvSwiGLUColumnVec2SplitKernel(
    const W* __restrict__ wGate, const W* __restrict__ wUp, const X* __restrict__ x,
    const X* __restrict__ skip, const X* __restrict__ gamma, X* __restrict__ hiddenOut,
    LongType gammaStride, float epsilon,
    float4* __restrict__ splitOut, float* __restrict__ splitSumSq,
    unsigned int* __restrict__ tickets, Y* __restrict__ y,
    LongType K, LongType N, int splitK) {
    extern __shared__ double fusedSwiGLUSplitShared[];
    float* partials = reinterpret_cast<float*>(fusedSwiGLUSplitShared);
    float* sNormX = partials + 4u * kFusedSwiGLUWarpSize * blockDim.y;
    const LongType colPair = static_cast<LongType>(blockIdx.x) * kFusedSwiGLUWarpSize + threadIdx.x;
    const LongType row0 = colPair * 2;
    const LongType depthStridePairs = N / 2;
    const int splitIdx = static_cast<int>(blockIdx.y);
    const LongType perSplit = (K + splitK - 1) / splitK;
    const LongType kStart = static_cast<LongType>(splitIdx) * perSplit;
    const LongType kEnd = (kStart + perSplit < K) ? (kStart + perSplit) : K;
    const LongType sliceLen = kStart < kEnd ? (kEnd - kStart) : 0;

    if constexpr (HasSkipRms) {
        float* sRed = sNormX + perSplit;
        const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
        const unsigned int nThreads = blockDim.x * blockDim.y;
        const bool writeHidden = (blockIdx.x == 0) && (hiddenOut != nullptr);
        float sumSq = 0.0f;
        for (LongType i = tid; i < sliceLen; i += nThreads) {
            const LongType k = kStart + i;
            const float h = static_cast<float>(x[k]) + static_cast<float>(skip[k]);
            if (writeHidden) {
                hiddenOut[k] = static_cast<X>(h);
            }
            sumSq += h * h;
            sNormX[i] = h * static_cast<float>(gamma[k * gammaStride]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            sumSq += __shfl_down_sync(0xffffffffu, sumSq, off);
        }
        if (threadIdx.x == 0) {
            sRed[threadIdx.y] = sumSq;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            for (unsigned int w = 0; w < blockDim.y; ++w) {
                total += sRed[w];
            }
            splitSumSq[static_cast<LongType>(splitIdx) * gridDim.x + blockIdx.x] = total;
        }
    }

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;
    if (row0 < N && sliceLen > 0) {
        const uint32_t* __restrict__ gPairs = reinterpret_cast<const uint32_t*>(wGate);
        const uint32_t* __restrict__ uPairs = reinterpret_cast<const uint32_t*>(wUp);
        const LongType step = blockDim.y;
        const LongType stepPairs = step * depthStridePairs;
        const LongType unrollSpan = step * (kFusedSwiGLUStagedLoads - 1);
        LongType localK = threadIdx.y;
        const uint32_t* gPtr = gPairs + (kStart + localK) * depthStridePairs + colPair;
        const uint32_t* uPtr = uPairs + (kStart + localK) * depthStridePairs + colPair;
        for (; localK + unrollSpan < sliceLen; localK += step * kFusedSwiGLUStagedLoads) {
            uint32_t rawG[kFusedSwiGLUStagedLoads];
            uint32_t rawU[kFusedSwiGLUStagedLoads];
            float xVal[kFusedSwiGLUStagedLoads];
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                rawG[j] = __ldg(gPtr + j * stepPairs);
                rawU[j] = __ldg(uPtr + j * stepPairs);
                if constexpr (HasSkipRms) {
                    xVal[j] = sNormX[localK + j * step];
                } else {
                    xVal[j] = fusedSwiGLULoadX(x + kStart + localK + j * step);
                }
            }
            gPtr += kFusedSwiGLUStagedLoads * stepPairs;
            uPtr += kFusedSwiGLUStagedLoads * stepPairs;
#pragma unroll
            for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j]);
                const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j]);
                g0 = fmaf(fg.x, xVal[j], g0);
                g1 = fmaf(fg.y, xVal[j], g1);
                u0 = fmaf(fu.x, xVal[j], u0);
                u1 = fmaf(fu.y, xVal[j], u1);
            }
        }
        for (; localK < sliceLen; localK += step) {
            const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(gPtr));
            const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(uPtr));
            gPtr += stepPairs;
            uPtr += stepPairs;
            const float xv = HasSkipRms ? sNormX[localK] : fusedSwiGLULoadX(x + kStart + localK);
            g0 = fmaf(fg.x, xv, g0);
            g1 = fmaf(fg.y, xv, g1);
            u0 = fmaf(fu.x, xv, u0);
            u1 = fmaf(fu.y, xv, u1);
        }
    }
    if (threadIdx.y > 0) {
        const unsigned int base = (threadIdx.y - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
        partials[base]                            = g0;
        partials[base + kFusedSwiGLUWarpSize]     = g1;
        partials[base + 2u * kFusedSwiGLUWarpSize] = u0;
        partials[base + 3u * kFusedSwiGLUWarpSize] = u1;
    }
    __syncthreads();
    if (threadIdx.y != 0) return;

    if (row0 < N) {
        float tg0 = g0, tg1 = g1, tu0 = u0, tu1 = u1;
        for (unsigned int part = 1; part < blockDim.y; ++part) {
            const unsigned int base = (part - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
            tg0 += partials[base];
            tg1 += partials[base + kFusedSwiGLUWarpSize];
            tu0 += partials[base + 2u * kFusedSwiGLUWarpSize];
            tu1 += partials[base + 3u * kFusedSwiGLUWarpSize];
        }
        splitOut[static_cast<LongType>(splitIdx) * depthStridePairs + colPair] =
            make_float4(tg0, tg1, tu0, tu1);
    }
    if (fusedSwiGLUArriveTicketWarp0(tickets, blockIdx.x, splitK)) {
        float invRms = 1.0f;
        if constexpr (HasSkipRms) {
            if (threadIdx.x == 0) {
                float totalSq = 0.0f;
                const float* sqPtr = splitSumSq + blockIdx.x;
                for (int s = 0; s < splitK; ++s) {
                    totalSq += fusedSwiGLULoadSplitFloat(sqPtr);
                    sqPtr += gridDim.x;
                }
                invRms = rsqrtf(totalSq / static_cast<float>(K) + epsilon);
            }
            invRms = __shfl_sync(0xffffffffu, invRms, 0);
        }
        if (row0 < N) {
            float tg0 = 0.0f, tg1 = 0.0f, tu0 = 0.0f, tu1 = 0.0f;
            const float4* splitPtr = splitOut + colPair;
            for (int s = 0; s < splitK; ++s) {
                const float4 v = fusedSwiGLULoadSplitPartial4(splitPtr);
                splitPtr += depthStridePairs;
                tg0 += v.x;
                tg1 += v.y;
                tu0 += v.z;
                tu1 += v.w;
            }
            if constexpr (HasSkipRms) {
                tg0 *= invRms;
                tg1 *= invRms;
                tu0 *= invRms;
                tu1 *= invRms;
            }
            storeFusedSwiGLUPair(y, row0, tg0, tg1, tu0, tu1);
        }
    }
}

template <typename W, typename X, typename Y, bool HasSkipRms>
static SD_KERNEL void fusedGemvSwiGLUColumnVec2Kernel(
    const W* __restrict__ wGate, const W* __restrict__ wUp, const X* __restrict__ x,
    const X* __restrict__ skip, const X* __restrict__ gamma, X* __restrict__ hiddenOut,
    LongType gammaStride, float epsilon,
    Y* __restrict__ y, LongType K, LongType N) {
    extern __shared__ double fusedSwiGLUShared[];
    float* partials = reinterpret_cast<float*>(fusedSwiGLUShared);
    float* sNormX = partials + 4u * kFusedSwiGLUWarpSize * blockDim.y;
    float invRms = 1.0f;
    if constexpr (HasSkipRms) {
        float* sRed = sNormX + K;
        invRms = fusedSwiGLUSkipRmsPrologue<X>(x, skip, gamma, hiddenOut, sNormX, sRed, K, gammaStride,
                                               epsilon, blockIdx.x == 0);
    }
    const LongType depthStridePairs = N / 2;
    const LongType tiles = (N + 2 * kFusedSwiGLUWarpSize - 1) / (2 * kFusedSwiGLUWarpSize);
    const uint32_t* __restrict__ gPairs = reinterpret_cast<const uint32_t*>(wGate);
    const uint32_t* __restrict__ uPairs = reinterpret_cast<const uint32_t*>(wUp);
    const LongType step = blockDim.y;
    const LongType stepPairs = step * depthStridePairs;
    const LongType unrollSpan = step * (kFusedSwiGLUStagedLoads - 1);

    for (LongType tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const LongType colPair = tile * kFusedSwiGLUWarpSize + threadIdx.x;
        const LongType row0 = colPair * 2;
        float g0 = 0.0f, g1 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f;
        if (row0 < N) {
            LongType first = threadIdx.y;
            const uint32_t* gPtr = gPairs + first * depthStridePairs + colPair;
            const uint32_t* uPtr = uPairs + first * depthStridePairs + colPair;
            for (; first + unrollSpan < K; first += step * kFusedSwiGLUStagedLoads) {
                uint32_t rawG[kFusedSwiGLUStagedLoads];
                uint32_t rawU[kFusedSwiGLUStagedLoads];
                float xVal[kFusedSwiGLUStagedLoads];
#pragma unroll
                for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                    rawG[j] = __ldg(gPtr + j * stepPairs);
                    rawU[j] = __ldg(uPtr + j * stepPairs);
                    if constexpr (HasSkipRms) {
                        xVal[j] = sNormX[first + j * step];
                    } else {
                        xVal[j] = fusedSwiGLULoadX(x + first + j * step);
                    }
                }
                gPtr += kFusedSwiGLUStagedLoads * stepPairs;
                uPtr += kFusedSwiGLUStagedLoads * stepPairs;
#pragma unroll
                for (int j = 0; j < kFusedSwiGLUStagedLoads; ++j) {
                    const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(rawG[j]);
                    const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(rawU[j]);
                    g0 = fmaf(fg.x, xVal[j], g0);
                    g1 = fmaf(fg.y, xVal[j], g1);
                    u0 = fmaf(fu.x, xVal[j], u0);
                    u1 = fmaf(fu.y, xVal[j], u1);
                }
            }
            for (LongType k = first; k < K; k += step) {
                const float2 fg = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(gPtr));
                const float2 fu = FusedSwiGLUVec2Unpack<W>::unpack(__ldg(uPtr));
                gPtr += stepPairs;
                uPtr += stepPairs;
                const float xv = HasSkipRms ? sNormX[k] : fusedSwiGLULoadX(x + k);
                g0 = fmaf(fg.x, xv, g0);
                g1 = fmaf(fg.y, xv, g1);
                u0 = fmaf(fu.x, xv, u0);
                u1 = fmaf(fu.y, xv, u1);
            }
        }
        if (threadIdx.y > 0) {
            const unsigned int base = (threadIdx.y - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
            partials[base]                             = g0;
            partials[base + kFusedSwiGLUWarpSize]      = g1;
            partials[base + 2u * kFusedSwiGLUWarpSize] = u0;
            partials[base + 3u * kFusedSwiGLUWarpSize] = u1;
        }
        __syncthreads();
        if (threadIdx.y == 0 && row0 < N) {
            float tg0 = g0, tg1 = g1, tu0 = u0, tu1 = u1;
            for (unsigned int part = 1; part < blockDim.y; ++part) {
                const unsigned int base = (part - 1u) * (4u * kFusedSwiGLUWarpSize) + threadIdx.x;
                tg0 += partials[base];
                tg1 += partials[base + kFusedSwiGLUWarpSize];
                tu0 += partials[base + 2u * kFusedSwiGLUWarpSize];
                tu1 += partials[base + 3u * kFusedSwiGLUWarpSize];
            }
            if constexpr (HasSkipRms) {
                tg0 *= invRms;
                tg1 *= invRms;
                tu0 *= invRms;
                tu1 *= invRms;
            }
            storeFusedSwiGLUPair(y, row0, tg0, tg1, tu0, tu1);
        }
        if (tile + gridDim.x < tiles) __syncthreads();
    }
}

struct FusedSwiGLUSplitScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
    unsigned int* tickets = nullptr;
    size_t ticketCount = 0;
};

static int fusedSwiGLUDeviceSmCount(int device) {
    static int cached[16] = {};
    if (device < 0 || device >= 16) return 64;
    int sm = cached[device];
    if (sm <= 0) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sm <= 0) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "fusedSwiGLUDeviceSmCount");
            sm = 64;
        }
        cached[device] = sm;
    }
    return sm;
}

static bool ensureFusedSwiGLUSplitScratch(int device, size_t neededBytes, size_t neededTiles,
                                          cudaStream_t* stream, void*& outScratch,
                                          unsigned int*& outTickets) {
    static thread_local FusedSwiGLUSplitScratchSlot tl_scratch[16] = {};
    if (device < 0 || device >= 16) return false;
    auto& slot = tl_scratch[device];
    const bool dataOk = slot.ptr != nullptr && slot.bytes >= neededBytes;
    const bool ticketsOk = slot.tickets != nullptr && slot.ticketCount >= neededTiles;
    if (dataOk && ticketsOk) {
        outScratch = slot.ptr;
        outTickets = slot.tickets;
        return true;
    }
    if (DebugHelper::streamIsBeingCaptured(stream)) return false;
    if (!dataOk) {
        if (slot.ptr != nullptr) {
            cudaStreamSynchronize(*stream);
            cudaFree(slot.ptr);
            slot.ptr = nullptr;
            slot.bytes = 0;
        }
        const size_t allocBytes = neededBytes > (512 * 1024) ? neededBytes : (512 * 1024);
        void* p = nullptr;
        if (cudaMalloc(&p, allocBytes) != cudaSuccess || p == nullptr) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch");
            return false;
        }
        slot.ptr = p;
        slot.bytes = allocBytes;
    }
    if (!ticketsOk) {
        if (slot.tickets != nullptr) {
            cudaStreamSynchronize(*stream);
            cudaFree(slot.tickets);
            slot.tickets = nullptr;
            slot.ticketCount = 0;
        }
        const size_t allocTickets = neededTiles > 4096 ? neededTiles : 4096;
        unsigned int* t = nullptr;
        if (cudaMalloc(&t, allocTickets * sizeof(unsigned int)) != cudaSuccess || t == nullptr) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch(tickets)");
            return false;
        }
        if (cudaMemset(t, 0, allocTickets * sizeof(unsigned int)) != cudaSuccess) {
            DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureFusedSwiGLUSplitScratch(memset)");
            cudaFree(t);
            return false;
        }
        slot.tickets = t;
        slot.ticketCount = allocTickets;
    }
    outScratch = slot.ptr;
    outTickets = slot.tickets;
    return true;
}

template <typename W, typename X, typename Y>
static bool launchFusedGemvSwiGLUImpl(LaunchContext* context, NDArray* x, NDArray* wGate,
                                      NDArray* wUp, NDArray* output, LongType K, LongType N,
                                      NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon) {
    const dim3 dims = getLaunchDims("mixed_gemv_columns");
    if (dims.x == 0 || dims.y < kFusedSwiGLUWarpSize) return false;
    const bool hasSkipRms = (skip != nullptr && gamma != nullptr);
    if (hasSkipRms && K > 4096) return false;

    cudaStream_t* stream = context->getCudaStream();
    int dev = 0;
    const bool haveDev = (cudaGetDevice(&dev) == cudaSuccess);
    const int smCount = haveDev ? fusedSwiGLUDeviceSmCount(dev) : 64;
    const unsigned int warps = dims.y / kFusedSwiGLUWarpSize;
    const unsigned int splitWarps = warps >= 4u ? 4u : warps;
    const LongType vec2Tiles = (N + 2 * kFusedSwiGLUWarpSize - 1) / (2 * kFusedSwiGLUWarpSize);

    void* scratch = nullptr;
    unsigned int* tickets = nullptr;
    size_t splitOutBytes = 0u;
    int splitK = 1;
    if (haveDev && vec2Tiles >= 1 && vec2Tiles < smCount && vec2Tiles <= 65535 && K >= 256) {
        const int baseMaxByDepth = static_cast<int>(K / 64 < 16 ? K / 64 : 16);
        const int maxByDepth = (vec2Tiles * baseMaxByDepth < smCount)
                                   ? static_cast<int>(K / 32 < 16 ? K / 32 : 16)
                                   : baseMaxByDepth;
        const int desired = static_cast<int>((smCount * 2) / vec2Tiles);
        const int candidateSplitK = desired < maxByDepth ? desired : maxByDepth;
        if (candidateSplitK >= 2) {
            splitOutBytes = ((static_cast<size_t>(candidateSplitK) * static_cast<size_t>(N / 2) * sizeof(float4) + 15u) &
                             ~size_t(15u));
            const size_t sumSqBytes =
                hasSkipRms ? static_cast<size_t>(candidateSplitK) * static_cast<size_t>(vec2Tiles) * sizeof(float) : 0u;
            const size_t scratchBytes = splitOutBytes + sumSqBytes;
            if (ensureFusedSwiGLUSplitScratch(dev, scratchBytes, static_cast<size_t>(vec2Tiles),
                                              stream, scratch, tickets)) {
                splitK = candidateSplitK;
            }
        }
    }

    NDArray::prepareSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    const void* gBuf = wGate->specialBuffer();
    const void* uBuf = wUp->specialBuffer();
    if (gBuf == nullptr || uBuf == nullptr ||
        (reinterpret_cast<uintptr_t>(gBuf) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(uBuf) & 3u) != 0u) {
        return false;
    }

    const auto* wGatePtr  = static_cast<const W*>(gBuf);
    const auto* wUpPtr    = static_cast<const W*>(uBuf);
    const auto* xPtr      = static_cast<const X*>(x->specialBuffer());
    const auto* skipPtr   = hasSkipRms ? static_cast<const X*>(skip->specialBuffer()) : nullptr;
    const auto* gammaPtr  = hasSkipRms ? static_cast<const X*>(gamma->specialBuffer()) : nullptr;
    auto* hiddenOutPtr    = (hasSkipRms && hiddenOut != nullptr) ? static_cast<X*>(hiddenOut->specialBuffer()) : nullptr;
    const LongType gammaStride = hasSkipRms ? gamma->strideAt(0) : 1;
    const float epsF      = static_cast<float>(epsilon);
    auto* yPtr            = static_cast<Y*>(output->specialBuffer());

    if (splitK >= 2) {
        const LongType perSplit = (K + splitK - 1) / splitK;
        const size_t splitSkipExtraShared =
            hasSkipRms ? static_cast<size_t>(perSplit + 32) * sizeof(float) : 0u;
        const size_t splitShared =
            static_cast<size_t>(4u * kFusedSwiGLUWarpSize * splitWarps) * sizeof(float) + splitSkipExtraShared;
        auto* splitSumSq = hasSkipRms
                               ? reinterpret_cast<float*>(reinterpret_cast<char*>(scratch) + splitOutBytes)
                               : nullptr;
        const dim3 splitGrid(static_cast<unsigned int>(vec2Tiles), static_cast<unsigned int>(splitK), 1u);
        if (hasSkipRms) {
            fusedGemvSwiGLUColumnVec2SplitKernel<W, X, Y, true>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, skipPtr, gammaPtr, hiddenOutPtr, gammaStride, epsF,
                    reinterpret_cast<float4*>(scratch), splitSumSq, tickets, yPtr, K, N, splitK);
        } else {
            fusedGemvSwiGLUColumnVec2SplitKernel<W, X, Y, false>
                <<<splitGrid, dim3(kFusedSwiGLUWarpSize, splitWarps), splitShared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, nullptr, nullptr, nullptr, 1, 0.0f,
                    reinterpret_cast<float4*>(scratch), nullptr, tickets, yPtr, K, N, splitK);
        }
    } else {
        const size_t skipExtraShared = hasSkipRms ? static_cast<size_t>(K + 32) * sizeof(float) : 0u;
        const unsigned int vec2Warps = warps >= 8u ? 8u : warps;
        const auto blocks = static_cast<unsigned int>(std::min<LongType>(dims.x, vec2Tiles));
        const size_t shared = std::max<size_t>(
            dims.z, static_cast<size_t>(4u * kFusedSwiGLUWarpSize * vec2Warps) * sizeof(float) + skipExtraShared);
        if (hasSkipRms) {
            fusedGemvSwiGLUColumnVec2Kernel<W, X, Y, true>
                <<<blocks, dim3(kFusedSwiGLUWarpSize, vec2Warps), shared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, skipPtr, gammaPtr, hiddenOutPtr, gammaStride, epsF,
                    yPtr, K, N);
        } else {
            fusedGemvSwiGLUColumnVec2Kernel<W, X, Y, false>
                <<<blocks, dim3(kFusedSwiGLUWarpSize, vec2Warps), shared, *stream>>>(
                    wGatePtr, wUpPtr, xPtr, nullptr, nullptr, nullptr, 1, 0.0f,
                    yPtr, K, N);
        }
    }
    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("fusedGemvSwiGLUColumnVec2 failed");
    }
    NDArray::registerSpecialUse({output, hiddenOut}, {x, wGate, wUp, skip, gamma});
    return true;
}

template <typename W>
static bool dispatchFusedGemvSwiGLUAct(LaunchContext* context, NDArray* x, NDArray* wGate,
                                       NDArray* wUp, NDArray* output, LongType K, LongType N,
                                       NDArray* skip, NDArray* gamma, NDArray* hiddenOut, double epsilon) {
    const DataType xDt = x->dataType();
    const DataType yDt = output->dataType();
    if (xDt == DataType::FLOAT32 && yDt == DataType::FLOAT32) {
        return launchFusedGemvSwiGLUImpl<W, float, float>(context, x, wGate, wUp, output, K, N,
                                                          skip, gamma, hiddenOut, epsilon);
    }
#ifdef HAS_FLOAT16
    if (xDt == DataType::HALF && yDt == DataType::HALF) {
        return launchFusedGemvSwiGLUImpl<W, float16, float16>(context, x, wGate, wUp, output, K, N,
                                                              skip, gamma, hiddenOut, epsilon);
    }
#endif
#ifdef HAS_BFLOAT16
    if (xDt == DataType::BFLOAT16 && yDt == DataType::BFLOAT16) {
        return launchFusedGemvSwiGLUImpl<W, bfloat16, bfloat16>(context, x, wGate, wUp, output, K, N,
                                                                skip, gamma, hiddenOut, epsilon);
    }
#endif
    return false;
}

}  // namespace

bool tryFusedGemvSwiGLU(LaunchContext* context, NDArray* x, NDArray* wGate, NDArray* wUp,
                        NDArray* output, NDArray* skip, NDArray* gamma,
                        NDArray* hiddenOut, double epsilon) {
    if (context == nullptr || x == nullptr || wGate == nullptr || wUp == nullptr || output == nullptr) {
        return false;
    }
    if (x->isEmpty() || wGate->isEmpty() || wUp->isEmpty() || output->isEmpty()) return false;
    if (wGate->dataType() != wUp->dataType()) return false;
    if (wGate->rankOf() != 2 || wUp->rankOf() != 2) return false;

    const LongType K = wGate->sizeAt(0);
    const LongType N = wGate->sizeAt(1);
    if (K < 64 || N < 64 || (N & 1) != 0) return false;
    if (wUp->sizeAt(0) != K || wUp->sizeAt(1) != N) return false;
    if (x->lengthOf() != K || output->lengthOf() != N) return false;

    // Require dense C-order contiguous inputs/outputs and non-aliasing output buffer.
    if (x->ordering() != 'c' || !shape::strideDescendingCAscendingF(x->shapeInfo())) return false;
    if (output->ordering() != 'c' || !shape::strideDescendingCAscendingF(output->shapeInfo())) return false;
    if (wGate->ordering() != 'c' || !shape::strideDescendingCAscendingF(wGate->shapeInfo()) ||
        wGate->strideAt(1) != 1 || wGate->strideAt(0) != N) return false;
    if (wUp->ordering() != 'c' || !shape::strideDescendingCAscendingF(wUp->shapeInfo()) ||
        wUp->strideAt(1) != 1 || wUp->strideAt(0) != N) return false;
    if (output->dataBuffer() == x->dataBuffer() || output->dataBuffer() == wGate->dataBuffer() ||
        output->dataBuffer() == wUp->dataBuffer()) return false;

    const bool hasSkipRms = (skip != nullptr || gamma != nullptr);
    if (hasSkipRms) {
        if (skip == nullptr || gamma == nullptr) return false;
        if (K > 4096) return false;
        if (skip->isEmpty() || gamma->isEmpty()) return false;
        if (skip->dataType() != x->dataType() || gamma->dataType() != x->dataType()) return false;
        if (skip->lengthOf() != K || gamma->lengthOf() != K || gamma->rankOf() != 1) return false;
        if (skip->ordering() != 'c' || !shape::strideDescendingCAscendingF(skip->shapeInfo())) return false;
        if (output->dataBuffer() == skip->dataBuffer() || output->dataBuffer() == gamma->dataBuffer()) return false;
        if (hiddenOut != nullptr) {
            if (hiddenOut->isEmpty() || hiddenOut->dataType() != x->dataType() || hiddenOut->lengthOf() != K) return false;
            if (hiddenOut->ordering() != 'c' || !shape::strideDescendingCAscendingF(hiddenOut->shapeInfo())) return false;
            // Disallow aliasing hiddenOut with x/skip/gamma/output so block (0,0) can write safely
            // while other blocks read x/skip/gamma concurrently.
            if (hiddenOut->dataBuffer() == x->dataBuffer() || hiddenOut->dataBuffer() == skip->dataBuffer() ||
                hiddenOut->dataBuffer() == gamma->dataBuffer() || hiddenOut->dataBuffer() == output->dataBuffer()) {
                return false;
            }
        }
    }

#ifdef HAS_FLOAT16
    if (wGate->dataType() == DataType::HALF) {
        return dispatchFusedGemvSwiGLUAct<float16>(context, x, wGate, wUp, output, K, N,
                                                  skip, gamma, hiddenOut, epsilon);
    }
#endif
#ifdef HAS_BFLOAT16
    if (wGate->dataType() == DataType::BFLOAT16) {
        return dispatchFusedGemvSwiGLUAct<bfloat16>(context, x, wGate, wUp, output, K, N,
                                                   skip, gamma, hiddenOut, epsilon);
    }
#endif
    return false;
}
#endif  // NOT_EXCLUDED(OP_fused_gemm_swiglu)

}  // namespace helpers
}  // namespace ops
}  // namespace sd
