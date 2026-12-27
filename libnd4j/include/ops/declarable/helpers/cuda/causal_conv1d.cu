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

#include <array/ArrayByteOverlap.h>
#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <helpers/DebugHelper.h>
#include <array/NDArray.h>
#include <math/templatemath.h>
#include <ops/op_types.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ops/declarable/helpers/causal_conv1d.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>
#include <ops/declarable/helpers/reproducible_math.h>

namespace sd {
namespace ops {
namespace helpers {

// One thread per element, no stride: the named grid cap must cover ceil(work / block). getGridStrideLaunchDims validates every axis of the
// named key (environment overrides included); the check below rejects a cap that would silently leave elements unprocessed.
static dim3 causalConvItemDims(const char* key, LongType work) {
  const dim3 dims = getGridStrideLaunchDims(key, work);
  if (work > 0 && static_cast<LongType>(dims.x) * static_cast<LongType>(dims.y) < work)
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(dims.x) + " x block " + std::to_string(dims.y) +
                     " does not cover " + std::to_string(work) + " elements; the kernels map one thread per element and do not stride")
                        .c_str());
  return dims;
}

template <typename X, typename AccT>
SD_DEVICE SD_INLINE void storeCausalConvOut(X* __restrict__ out, float* __restrict__ outF32,
                                            LongType idx, AccT sum) {
    if (outF32 != nullptr) {
        outF32[idx] = static_cast<float>(static_cast<X>(sum));
    } else {
        out[idx] = static_cast<X>(sum);
    }
}

template <typename X, typename AccT>
SD_DEVICE SD_INLINE void storeCausalConvOutStreaming(X* __restrict__ out, float* __restrict__ outF32,
                                                     LongType idx, AccT sum) {
    if (outF32 != nullptr) {
        __stcs(outF32 + idx, static_cast<float>(static_cast<X>(sum)));
    } else if constexpr (std::is_same<X, float>::value) {
        __stcs(out + idx, static_cast<float>(sum));
    } else {
        out[idx] = static_cast<X>(sum);
    }
}

// One thread per (batch, time, channel) element. Activations/state/output use X;
// weights may use a lower-precision storage type W. When outF32 != nullptr, output
// is written as float(X(sum)) (bit-exact fused upcast for HALF/BFLOAT16 -> FLOAT32).
template <typename X, typename W, typename S>
SD_KERNEL void causalConv1dKernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* __restrict__ stateIn,
    X* __restrict__ out,
    float* __restrict__ outF32,
    const LongType B, const LongType L, const LongType D, const LongType K,
    const LongType dilation,
    const int activation,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = B * L * D;
    if (idx >= total) return;

    const LongType d = idx % D;
    const LongType t = (idx / D) % L;
    const LongType b = idx / (L * D);
    const LongType stateLen = (K - 1) * dilation;

    // Causal convolution matching PyTorch F.conv1d with left-padding:
    //   F.conv1d(x, w.unsqueeze(1), padding=(K-1)*dilation, dilation=dilation)[:, :, :L]
    // weight[K-1] multiplies x[t] (current), weight[0] multiplies x[t-(K-1)*dilation] (oldest)
    // Accumulate in AccT (double for T=double, float otherwise) for precision.
    AccT sum = static_cast<AccT>(0);
    for (LongType kk = 0; kk < K; ++kk) {
        LongType srcT = t - kk * dilation;
        AccT x_val;
        if (srcT >= 0) {
            x_val = static_cast<AccT>(x[b * xS0 + srcT * xS1 + d * xS2]);
        } else if (stateIn != nullptr) {
            LongType stateIdx = stateLen + srcT;
            x_val = (stateIdx >= 0) ? static_cast<AccT>(stateIn[b * siS0 + d * siS1 + stateIdx * siS2]) : static_cast<AccT>(0);
        } else {
            x_val = static_cast<AccT>(0);
        }
        const AccT weightValue = static_cast<AccT>(
            weight[d * wChanStride + (K - 1 - kk) * wDimStride]);
        const AccT product = reproducible::multiply<AccT>(weightValue, x_val);
        sum = reproducible::add<AccT>(sum, product);
    }

    if (bias != nullptr) {
        sum = reproducible::add<AccT>(sum, static_cast<AccT>(bias[d * biasStride]));
    }

    if (activation == 1) {
        const AccT one = static_cast<AccT>(1);
        const AccT sigmoid = reproducible::divide<AccT>(
            one, reproducible::add<AccT>(
                one, reproducible::fastExp<AccT>(-sum)));
        sum = reproducible::multiply<AccT>(sum, sigmoid);
    }

    storeCausalConvOut<X, AccT>(out, outF32, b * oS0 + t * oS1 + d * oS2, sum);
}

// Update conv state: store the last K-1 real timesteps of one (batch, channel) row. One thread walks the row's slots
// in ascending order, and slot kk reads stateIn slot effectiveLen + kk >= kk, which no earlier step of the row has
// written, so stateIn and stateOut may be the same view (ArrayByteOverlap::IN_PLACE, admitted by
// causalConv1dWithPrefix) and neither pointer is __restrict__. A thread per slot raced there: for 0 < effectiveLen <
// K-1, the thread of slot kk - effectiveLen read the element the thread of slot kk wrote.
template <typename X, typename S>
SD_KERNEL void convStateUpdateKernel(
    const X* __restrict__ x,
    const S* stateIn,
    const LongType* __restrict__ actualLen,
    S* stateOut,
    const LongType B, const LongType L, const LongType D, const LongType stateLen,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType siS0, const LongType siS1, const LongType siS2,
    const LongType soS0, const LongType soS1, const LongType soS2) {

    const LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= B * D) return;

    const LongType d = row % D;
    const LongType b = row / D;

    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        effectiveLen = actualLen[0];
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }
    for (LongType kk = 0; kk < stateLen; ++kk) {
        const LongType srcT = effectiveLen - stateLen + kk;
        S val = static_cast<S>(0);
        if (srcT >= 0) {
            val = static_cast<S>(x[b * xS0 + srcT * xS1 + d * xS2]);
        } else if (stateIn != nullptr) {
            const LongType stateIdx = stateLen + srcT;
            if (stateIdx >= 0) {
                val = stateIn[b * siS0 + d * siS1 + stateIdx * siS2];
            }
        }
        stateOut[b * soS0 + d * soS1 + kk * soS2] = val;
    }
}

// Prefix history capture: for every prefix boundary m, slot m-1 stores the same
// history element resolution the final state performs at srcT = m - stateLen + kk.
// prefixOut [W, B, D, stateLen] is written through its own strides (pS*): a caller's view is written where its coordinates
// are, never at a dense row-major offset.
template <typename X, typename S>
SD_KERNEL void convPrefixHistoryKernel(
    const X* __restrict__ x,
    const S* __restrict__ stateIn,
    const LongType* __restrict__ actualLen,
    S* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType D, const LongType stateLen,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType siS0, const LongType siS1, const LongType siS2,
    const LongType pS0, const LongType pS1, const LongType pS2, const LongType pS3) {

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = prefixW * B * D * stateLen;
    if (idx >= total) return;

    const LongType kk = idx % stateLen;
    const LongType d = (idx / stateLen) % D;
    const LongType b = (idx / (D * stateLen)) % B;
    const LongType mIdx = idx / (B * D * stateLen);  // slot index, history for m = mIdx+1

    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        effectiveLen = actualLen[0];
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }
    if (mIdx >= effectiveLen) {
        prefixOut[mIdx * pS0 + b * pS1 + d * pS2 + kk * pS3] = static_cast<S>(0);
        return;
    }

    const LongType m = mIdx + 1;
    const LongType srcT = m - stateLen + kk;
    S val = static_cast<S>(0);
    if (srcT >= 0) {
        val = static_cast<S>(x[b * xS0 + srcT * xS1 + d * xS2]);
    } else if (stateIn != nullptr) {
        const LongType stateIdx = stateLen + srcT;
        if (stateIdx >= 0) {
            val = stateIn[b * siS0 + d * siS1 + stateIdx * siS2];
        }
    }
    prefixOut[mIdx * pS0 + b * pS1 + d * pS2 + kk * pS3] = val;
}

// Fused decode kernel for L == 1 (no prefix capture): computes the causal conv output AND updates
// conv state in a single launch, reading x[b,0,d] and stateIn[b,d,0..K-2] once from global memory.
// stateIn and stateOut may alias identically (ArrayByteOverlap::IN_PLACE), so neither is __restrict__.
template <typename X, typename W, typename S>
SD_KERNEL void causalConv1dDecodeFusedKernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* stateIn,
    const LongType* __restrict__ actualLen,
    X* __restrict__ out,
    float* __restrict__ outF32,
    S* stateOut,
    const LongType B, const LongType D, const LongType K,
    const int activation,
    const LongType xS0, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2,
    const LongType soS0, const LongType soS1, const LongType soS2) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= B * D) return;

    const LongType b = (B == 1) ? 0 : (row / D);
    const LongType d = (B == 1) ? row : (row - b * D);

    const X xRaw = x[b * xS0 + d * xS2];
    const LongType wBase = d * wChanStride;
    const LongType siBase = b * siS0 + d * siS1;
    const LongType soBase = b * soS0 + d * soS1;

    LongType effectiveLen = 1;
    if (actualLen != nullptr) {
        effectiveLen = actualLen[0];
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > 1) effectiveLen = 1;
    }

    AccT sum = static_cast<AccT>(0);
    {
        const AccT wCur = static_cast<AccT>(weight[wBase + (K - 1) * wDimStride]);
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(wCur, static_cast<AccT>(xRaw)));
    }

    if (K <= 8) {
        S sReg[7];
        const LongType stateLen = K - 1;
        if (stateIn != nullptr) {
            for (LongType s = 0; s < stateLen; ++s) {
                sReg[s] = stateIn[siBase + s * siS2];
            }
        } else {
            for (LongType s = 0; s < stateLen; ++s) {
                sReg[s] = static_cast<S>(0);
            }
        }
        for (LongType kk = 1; kk < K; ++kk) {
            const LongType sIdx = stateLen - kk;
            const AccT wVal = static_cast<AccT>(weight[wBase + sIdx * wDimStride]);
            sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(wVal, static_cast<AccT>(sReg[sIdx])));
        }
        if (bias != nullptr) {
            sum = reproducible::add<AccT>(sum, static_cast<AccT>(bias[d * biasStride]));
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        storeCausalConvOut<X, AccT>(out, outF32, b * oS0 + d * oS2, sum);

        if (effectiveLen == 0) {
            for (LongType s = 0; s < stateLen; ++s) {
                stateOut[soBase + s * soS2] = sReg[s];
            }
        } else {
            for (LongType s = 0; s < stateLen - 1; ++s) {
                stateOut[soBase + s * soS2] = sReg[s + 1];
            }
            stateOut[soBase + (stateLen - 1) * soS2] = static_cast<S>(xRaw);
        }
    } else {
        for (LongType kk = 1; kk < K; ++kk) {
            const LongType sIdx = (K - 1) - kk;
            const AccT xVal = (stateIn != nullptr) ? static_cast<AccT>(stateIn[siBase + sIdx * siS2]) : static_cast<AccT>(0);
            const AccT wVal = static_cast<AccT>(weight[wBase + sIdx * wDimStride]);
            sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(wVal, xVal));
        }
        if (bias != nullptr) {
            sum = reproducible::add<AccT>(sum, static_cast<AccT>(bias[d * biasStride]));
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        storeCausalConvOut<X, AccT>(out, outF32, b * oS0 + d * oS2, sum);

        const LongType stateLen = K - 1;
        if (effectiveLen == 0) {
            for (LongType s = 0; s < stateLen; ++s) {
                stateOut[soBase + s * soS2] = (stateIn != nullptr) ? stateIn[siBase + s * siS2] : static_cast<S>(0);
            }
        } else {
            // Ascending order is safe even when stateIn == stateOut (in-place).
            for (LongType s = 0; s < stateLen - 1; ++s) {
                stateOut[soBase + s * soS2] = (stateIn != nullptr) ? stateIn[siBase + (s + 1) * siS2] : static_cast<S>(0);
            }
            stateOut[soBase + (stateLen - 1) * soS2] = static_cast<S>(xRaw);
        }
    }
}

// Time-tiled prefill kernel for L > 1 and K <= 8: each thread processes TILE_T consecutive timesteps
// for one (b, d), caching weight[d, 0..K-1], bias[d], and a K-element sliding window of x in registers.
// Consecutive threads walk consecutive d so every memory access is coalesced along the channel axis.
template <typename X, typename W, typename S, int TILE_T = 8>
SD_KERNEL void causalConv1dPrefillTiledKernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* __restrict__ stateIn,
    X* __restrict__ out,
    float* __restrict__ outF32,
    const LongType B, const LongType L, const LongType D, const LongType K,
    const LongType numTimeTiles,
    const int activation,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = B * numTimeTiles * D;
    if (idx >= total) return;

    LongType b = 0;
    LongType tileIdx = 0;
    LongType d = 0;
    if (B == 1) {
        tileIdx = idx / D;
        d = idx - tileIdx * D;
    } else {
        const LongType td = idx / D;
        d = idx - td * D;
        b = td / numTimeTiles;
        tileIdx = td - b * numTimeTiles;
    }

    const LongType tStart = tileIdx * TILE_T;
    const LongType tEnd = (tStart + TILE_T < L) ? (tStart + TILE_T) : L;

    const LongType wBase = d * wChanStride;
    AccT wReg[8];
    for (LongType kk = 0; kk < K; ++kk) {
        wReg[kk] = static_cast<AccT>(weight[wBase + (K - 1 - kk) * wDimStride]);
    }
    const bool hasBias = (bias != nullptr);
    const AccT biasVal = hasBias ? static_cast<AccT>(bias[d * biasStride]) : static_cast<AccT>(0);

    const LongType xBD = b * xS0 + d * xS2;
    const LongType oBD = b * oS0 + d * oS2;
    const LongType siBD = b * siS0 + d * siS1;

    // Preload history for t = tStart: hist[kk] holds x[tStart - kk] for kk = 1..K-1.
    AccT hist[8];
    for (LongType kk = 1; kk < K; ++kk) {
        const LongType srcT = tStart - kk;
        if (srcT >= 0) {
            hist[kk] = static_cast<AccT>(x[xBD + srcT * xS1]);
        } else if (stateIn != nullptr) {
            const LongType stateIdx = (K - 1) + srcT;
            hist[kk] = (stateIdx >= 0) ? static_cast<AccT>(stateIn[siBD + stateIdx * siS2]) : static_cast<AccT>(0);
        } else {
            hist[kk] = static_cast<AccT>(0);
        }
    }

    for (LongType t = tStart; t < tEnd; ++t) {
        hist[0] = static_cast<AccT>(x[xBD + t * xS1]);
        AccT sum = static_cast<AccT>(0);
        for (LongType kk = 0; kk < K; ++kk) {
            sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(wReg[kk], hist[kk]));
        }
        if (hasBias) {
            sum = reproducible::add<AccT>(sum, biasVal);
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        storeCausalConvOut<X, AccT>(out, outF32, oBD + t * oS1, sum);

        for (LongType kk = K - 1; kk > 0; --kk) {
            hist[kk] = hist[kk - 1];
        }
    }
}

// Register-resident K == 4 specialization of causalConv1dPrefillTiledKernel:
// keeps all 4 weights and the 4-element sliding window in scalar registers (STACK:0
// instead of STACK:64 local-memory spills) for standard GDN/Mamba short-conv prefill.
template <typename X, typename W, typename S, int TILE_T = 8>
SD_KERNEL __launch_bounds__(256, 4) void causalConv1dPrefillTiledK4Kernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* __restrict__ stateIn,
    X* __restrict__ out,
    float* __restrict__ outF32,
    const LongType B, const LongType L, const LongType D,
    const LongType numTimeTiles,
    const int activation,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = B * numTimeTiles * D;
    if (idx >= total) return;

    LongType b = 0;
    LongType tileIdx = 0;
    LongType d = 0;
    if (total <= 0xffffffffLL) {
        const uint32_t idx32 = static_cast<uint32_t>(idx);
        const uint32_t d32 = static_cast<uint32_t>(D);
        if (B == 1) {
            const uint32_t tq = idx32 / d32;
            tileIdx = static_cast<LongType>(tq);
            d = static_cast<LongType>(idx32 - tq * d32);
        } else {
            const uint32_t td = idx32 / d32;
            d = static_cast<LongType>(idx32 - td * d32);
            const uint32_t ntt32 = static_cast<uint32_t>(numTimeTiles);
            const uint32_t bq = td / ntt32;
            b = static_cast<LongType>(bq);
            tileIdx = static_cast<LongType>(td - bq * ntt32);
        }
    } else if (B == 1) {
        tileIdx = idx / D;
        d = idx - tileIdx * D;
    } else {
        const LongType td = idx / D;
        d = idx - td * D;
        b = td / numTimeTiles;
        tileIdx = td - b * numTimeTiles;
    }

    const LongType tStart = tileIdx * TILE_T;
    const LongType tEnd = (tStart + TILE_T < L) ? (tStart + TILE_T) : L;

    const LongType wBase = d * wChanStride;
    const AccT w0 = static_cast<AccT>(weight[wBase + 3 * wDimStride]);
    const AccT w1 = static_cast<AccT>(weight[wBase + 2 * wDimStride]);
    const AccT w2 = static_cast<AccT>(weight[wBase + 1 * wDimStride]);
    const AccT w3 = static_cast<AccT>(weight[wBase]);
    const bool hasBias = (bias != nullptr);
    const AccT biasVal = hasBias ? static_cast<AccT>(bias[d * biasStride]) : static_cast<AccT>(0);

    const LongType xBD = b * xS0 + d * xS2;
    const LongType oBD = b * oS0 + d * oS2;
    const LongType siBD = b * siS0 + d * siS1;

    auto loadX = [&](LongType off) -> AccT {
        if constexpr (std::is_same<X, float>::value || std::is_same<X, double>::value) {
            if constexpr (TILE_T >= 32) {
                return static_cast<AccT>(__ldcs(x + off));
            } else {
                return static_cast<AccT>(__ldg(x + off));
            }
        } else {
            return static_cast<AccT>(x[off]);
        }
    };
    auto loadHist = [&](LongType srcT) -> AccT {
        if (srcT >= 0) {
            return loadX(xBD + srcT * xS1);
        }
        if (stateIn != nullptr) {
            const LongType stateIdx = 3 + srcT;
            return (stateIdx >= 0) ? static_cast<AccT>(stateIn[siBD + stateIdx * siS2]) : static_cast<AccT>(0);
        }
        return static_cast<AccT>(0);
    };
    AccT h1 = loadHist(tStart - 1);
    AccT h2 = loadHist(tStart - 2);
    AccT h3 = loadHist(tStart - 3);

    LongType xOff = xBD + tStart * xS1;
    LongType oOff = oBD + tStart * oS1;
    AccT h0 = (tStart < tEnd) ? loadX(xOff) : static_cast<AccT>(0);
    for (LongType t = tStart; t < tEnd; ++t) {
        const LongType nextXOff = xOff + xS1;
        const AccT nextH0 = (t + 1 < tEnd) ? loadX(nextXOff) : static_cast<AccT>(0);
        AccT sum = static_cast<AccT>(0);
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w0, h0));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w1, h1));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w2, h2));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w3, h3));
        if (hasBias) {
            sum = reproducible::add<AccT>(sum, biasVal);
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        if constexpr (TILE_T >= 32) {
            storeCausalConvOutStreaming<X, AccT>(out, outF32, oOff, sum);
        } else {
            storeCausalConvOut<X, AccT>(out, outF32, oOff, sum);
        }
        xOff = nextXOff;
        oOff += oS1;
        h3 = h2;
        h2 = h1;
        h1 = h0;
        h0 = nextH0;
    }
}

// Vectorized 4-channel float4 prefill specialization for K == 4, X == float, dense channel stride (xS2 == 1, oS2 == 1, D % 4 == 0).
// Uses TILE_T = 32 (4x lower halo re-read overhead than TILE_T = 8: 9.4% vs 37.5%) and 128-bit coalesced float4 loads/stores.
template <typename W, typename S, int TILE_T = 32>
SD_KERNEL __launch_bounds__(256, 4) void causalConv1dPrefillTiledK4Vec4F32Kernel(
    const float* __restrict__ x,
    const W* __restrict__ weight,
    const float* __restrict__ bias,
    const S* __restrict__ stateIn,
    float* __restrict__ out,
    const LongType B, const LongType L, const LongType D,
    const LongType numTimeTiles,
    const int activation,
    const LongType xS0, const LongType xS1,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1,
    const LongType siS0, const LongType siS1, const LongType siS2) {

    const LongType dVecs = D >> 2;
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = B * numTimeTiles * dVecs;
    if (idx >= total) return;

    LongType b = 0;
    LongType tileIdx = 0;
    LongType dv = 0;
    if (total <= 0xffffffffLL) {
        const uint32_t idx32 = static_cast<uint32_t>(idx);
        const uint32_t dv32 = static_cast<uint32_t>(dVecs);
        if (B == 1) {
            const uint32_t tq = idx32 / dv32;
            tileIdx = static_cast<LongType>(tq);
            dv = static_cast<LongType>(idx32 - tq * dv32);
        } else {
            const uint32_t td = idx32 / dv32;
            dv = static_cast<LongType>(idx32 - td * dv32);
            const uint32_t ntt32 = static_cast<uint32_t>(numTimeTiles);
            const uint32_t bq = td / ntt32;
            b = static_cast<LongType>(bq);
            tileIdx = static_cast<LongType>(td - bq * ntt32);
        }
    } else if (B == 1) {
        tileIdx = idx / dVecs;
        dv = idx - tileIdx * dVecs;
    } else {
        const LongType td = idx / dVecs;
        dv = idx - td * dVecs;
        b = td / numTimeTiles;
        tileIdx = td - b * numTimeTiles;
    }
    const LongType d0 = dv << 2;
    const LongType tStart = tileIdx * TILE_T;
    const LongType tEnd = (tStart + TILE_T < L) ? (tStart + TILE_T) : L;

    float w0[4], w1[4], w2[4], w3[4], bVal[4];
    const bool hasBias = (bias != nullptr);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const LongType wb = (d0 + c) * wChanStride;
        w0[c] = static_cast<float>(weight[wb + 3 * wDimStride]);
        w1[c] = static_cast<float>(weight[wb + 2 * wDimStride]);
        w2[c] = static_cast<float>(weight[wb + 1 * wDimStride]);
        w3[c] = static_cast<float>(weight[wb]);
        bVal[c] = hasBias ? bias[(d0 + c) * biasStride] : 0.0f;
    }

    const float4* xVec = reinterpret_cast<const float4*>(x);
    float4* oVec = reinterpret_cast<float4*>(out);
    const LongType xS0v = xS0 >> 2;
    const LongType xS1v = xS1 >> 2;
    const LongType oS0v = oS0 >> 2;
    const LongType oS1v = oS1 >> 2;
    const LongType xBDv = b * xS0v + dv;
    const LongType oBDv = b * oS0v + dv;
    const LongType siB = b * siS0;

    auto loadHist4 = [&](LongType srcT) -> float4 {
        if (srcT >= 0) {
            return __ldcs(xVec + xBDv + srcT * xS1v);
        }
        if (stateIn != nullptr) {
            const LongType stateIdx = 3 + srcT;
            if (stateIdx >= 0) {
                return make_float4(
                    static_cast<float>(stateIn[siB + (d0 + 0) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 1) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 2) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 3) * siS1 + stateIdx * siS2]));
            }
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };

    float4 h1 = loadHist4(tStart - 1);
    float4 h2 = loadHist4(tStart - 2);
    float4 h3 = loadHist4(tStart - 3);

    auto convStep = [&](float x0, float x1, float x2, float x3, int c) -> float {
        float sum = 0.0f;
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w0[c], x0));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w1[c], x1));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w2[c], x2));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w3[c], x3));
        if (hasBias) {
            sum = reproducible::add<float>(sum, bVal[c]);
        }
        if (activation == 1) {
            const float sigmoid = reproducible::divide<float>(
                1.0f, reproducible::add<float>(1.0f, reproducible::fastExp<float>(-sum)));
            sum = reproducible::multiply<float>(sum, sigmoid);
        }
        return sum;
    };

    LongType xOffv = xBDv + tStart * xS1v;
    LongType oOffv = oBDv + tStart * oS1v;
    float4 h0 = (tStart < tEnd) ? __ldcs(xVec + xOffv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (LongType t = tStart; t < tEnd; ++t) {
        const LongType nextXOffv = xOffv + xS1v;
        const float4 nextH0 = (t + 1 < tEnd) ? __ldcs(xVec + nextXOffv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 res;
        res.x = convStep(h0.x, h1.x, h2.x, h3.x, 0);
        res.y = convStep(h0.y, h1.y, h2.y, h3.y, 1);
        res.z = convStep(h0.z, h1.z, h2.z, h3.z, 2);
        res.w = convStep(h0.w, h1.w, h2.w, h3.w, 3);
        oVec[oOffv] = res;
        xOffv = nextXOffv;
        oOffv += oS1v;
        h3 = h2;
        h2 = h1;
        h1 = h0;
        h0 = nextH0;
    }
}

// Round 149: Vectorized 4-channel-per-thread BF16/FP16 K=4 prefill kernel:
// 64-bit uint2 LDG.64 + STG.64 (256 B/warp = 2 full 128B cache lines per transaction), hardware
// bf16x2/f16x2 conversion, L2-resident writes for immediate gdpPrepareInputs/gdnChunk consumption,
// 4x fewer threads & memory instructions, and 100% bit-exact reproducible::add/multiply/divide/fastExp.
template <typename X16>
SD_DEVICE SD_INLINE float4 causalConvUnpack4T16(uint2 raw) {
    if constexpr (std::is_same<X16, float16>::value) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        return make_float4(
            __uint_as_float((raw.x & 0xFFFFu) << 16),
            __uint_as_float(raw.x & 0xFFFF0000u),
            __uint_as_float((raw.y & 0xFFFFu) << 16),
            __uint_as_float(raw.y & 0xFFFF0000u));
    }
}

template <typename X16>
SD_DEVICE SD_INLINE uint2 causalConvPack4T16(float a, float b, float c, float d) {
    if constexpr (std::is_same<X16, float16>::value) {
        const __half2 h0 = __floats2half2_rn(a, b);
        const __half2 h1 = __floats2half2_rn(c, d);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a, b);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(c, d);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
#else
        const bfloat16 vals[4] = {static_cast<bfloat16>(a), static_cast<bfloat16>(b),
                                  static_cast<bfloat16>(c), static_cast<bfloat16>(d)};
        uint2 out;
        memcpy(&out, vals, sizeof(uint2));
        return out;
#endif
    }
}

template <typename X16, typename W, typename S, int TILE_T = 64>
SD_KERNEL __launch_bounds__(256, 4) void causalConv1dPrefillTiledK4Vec4T16Kernel(
    const X16* __restrict__ x,
    const W* __restrict__ weight,
    const X16* __restrict__ bias,
    const S* __restrict__ stateIn,
    X16* __restrict__ out,
    float* __restrict__ outF32,
    const LongType B, const LongType L, const LongType D,
    const LongType numTimeTiles,
    const int activation,
    const LongType xS0, const LongType xS1,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1,
    const LongType siS0, const LongType siS1, const LongType siS2) {

    const LongType dVecs = D >> 2;
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType total = B * numTimeTiles * dVecs;
    if (idx >= total) return;

    LongType b = 0;
    LongType tileIdx = 0;
    LongType dv = 0;
    if (total <= 0xffffffffLL) {
        const uint32_t idx32 = static_cast<uint32_t>(idx);
        const uint32_t dv32 = static_cast<uint32_t>(dVecs);
        if (B == 1) {
            const uint32_t tq = idx32 / dv32;
            tileIdx = static_cast<LongType>(tq);
            dv = static_cast<LongType>(idx32 - tq * dv32);
        } else {
            const uint32_t td = idx32 / dv32;
            dv = static_cast<LongType>(idx32 - td * dv32);
            const uint32_t ntt32 = static_cast<uint32_t>(numTimeTiles);
            const uint32_t bq = td / ntt32;
            b = static_cast<LongType>(bq);
            tileIdx = static_cast<LongType>(td - bq * ntt32);
        }
    } else if (B == 1) {
        tileIdx = idx / dVecs;
        dv = idx - tileIdx * dVecs;
    } else {
        const LongType td = idx / dVecs;
        dv = idx - td * dVecs;
        b = td / numTimeTiles;
        tileIdx = td - b * numTimeTiles;
    }
    const LongType d0 = dv << 2;
    const LongType tStart = tileIdx * TILE_T;
    const LongType tEnd = (tStart + TILE_T < L) ? (tStart + TILE_T) : L;

    float w0[4], w1[4], w2[4], w3[4], bVal[4];
    const bool hasBias = (bias != nullptr);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const LongType wb = (d0 + c) * wChanStride;
        w0[c] = static_cast<float>(weight[wb + 3 * wDimStride]);
        w1[c] = static_cast<float>(weight[wb + 2 * wDimStride]);
        w2[c] = static_cast<float>(weight[wb + 1 * wDimStride]);
        w3[c] = static_cast<float>(weight[wb]);
        bVal[c] = hasBias ? static_cast<float>(bias[(d0 + c) * biasStride]) : 0.0f;
    }

    const uint2* xVec = reinterpret_cast<const uint2*>(x);
    uint2* oVec16 = reinterpret_cast<uint2*>(out);
    float4* oVecF32 = reinterpret_cast<float4*>(outF32);
    const LongType xS0v = xS0 >> 2;
    const LongType xS1v = xS1 >> 2;
    const LongType oS0v = oS0 >> 2;
    const LongType oS1v = oS1 >> 2;
    const LongType xBDv = b * xS0v + dv;
    const LongType oBDv = b * oS0v + dv;
    const LongType siB = b * siS0;

    auto loadHist4 = [&](LongType srcT) -> float4 {
        if (srcT >= 0) {
            return causalConvUnpack4T16<X16>(__ldg(xVec + xBDv + srcT * xS1v));
        }
        if (stateIn != nullptr) {
            const LongType stateIdx = 3 + srcT;
            if (stateIdx >= 0) {
                return make_float4(
                    static_cast<float>(stateIn[siB + (d0 + 0) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 1) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 2) * siS1 + stateIdx * siS2]),
                    static_cast<float>(stateIn[siB + (d0 + 3) * siS1 + stateIdx * siS2]));
            }
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };

    float4 h1 = loadHist4(tStart - 1);
    float4 h2 = loadHist4(tStart - 2);
    float4 h3 = loadHist4(tStart - 3);

    auto convStep = [&](float x0, float x1, float x2, float x3, int c) -> float {
        float sum = 0.0f;
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w0[c], x0));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w1[c], x1));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w2[c], x2));
        sum = reproducible::add<float>(sum, reproducible::multiply<float>(w3[c], x3));
        if (hasBias) {
            sum = reproducible::add<float>(sum, bVal[c]);
        }
        if (activation == 1) {
            const float sigmoid = reproducible::divide<float>(
                1.0f, reproducible::add<float>(1.0f, reproducible::fastExp<float>(-sum)));
            sum = reproducible::multiply<float>(sum, sigmoid);
        }
        return sum;
    };

    LongType xOffv = xBDv + tStart * xS1v;
    LongType oOffv = oBDv + tStart * oS1v;
    float4 h0 = (tStart < tEnd) ? causalConvUnpack4T16<X16>(__ldg(xVec + xOffv)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (LongType t = tStart; t < tEnd; ++t) {
        const LongType nextXOffv = xOffv + xS1v;
        const float4 nextH0 = (t + 1 < tEnd) ? causalConvUnpack4T16<X16>(__ldg(xVec + nextXOffv)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float r0 = convStep(h0.x, h1.x, h2.x, h3.x, 0);
        const float r1 = convStep(h0.y, h1.y, h2.y, h3.y, 1);
        const float r2 = convStep(h0.z, h1.z, h2.z, h3.z, 2);
        const float r3 = convStep(h0.w, h1.w, h2.w, h3.w, 3);
        const uint2 packed = causalConvPack4T16<X16>(r0, r1, r2, r3);
        if (oVecF32 != nullptr) {
            oVecF32[oOffv] = causalConvUnpack4T16<X16>(packed);
        } else {
            oVec16[oOffv] = packed;
        }
        xOffv = nextXOffv;
        oOffv += oS1v;
        h3 = h2;
        h2 = h1;
        h1 = h0;
        h0 = nextH0;
    }
}

// Fused short-window decode/MTP kernel for 1 <= L <= 8 and 2 <= K <= 8:
// computes all L causal-conv outputs, captures prefix history checkpoints
// (when prefixOut != nullptr), and writes the final conv state in ONE launch.
// Reads x[b, 0..L-1, d], stateIn[b, d, 0..K-2], weight[d, 0..K-1], and bias[d]
// ONCE into registers before any store (safe for in-place stateIn == stateOut).
template <typename X, typename W, typename S>
SD_KERNEL void causalConv1dWindowFusedKernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* stateIn,
    const LongType* __restrict__ actualLen,
    X* __restrict__ out,
    float* __restrict__ outF32,
    S* stateOut,
    S* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType D, const LongType K,
    const int activation,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2,
    const LongType soS0, const LongType soS1, const LongType soS2,
    const LongType pS0, const LongType pS1, const LongType pS2, const LongType pS3) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= B * D) return;

    const LongType b = (B == 1) ? 0 : (row / D);
    const LongType d = (B == 1) ? row : (row - b * D);
    const LongType stateLen = K - 1;

    const LongType wBase = d * wChanStride;
    AccT wReg[8];
    for (LongType kk = 0; kk < K; ++kk) {
        wReg[kk] = static_cast<AccT>(weight[wBase + (K - 1 - kk) * wDimStride]);
    }
    const bool hasBias = (bias != nullptr);
    const AccT biasVal = hasBias ? static_cast<AccT>(bias[d * biasStride]) : static_cast<AccT>(0);

    const LongType xBD = b * xS0 + d * xS2;
    const LongType oBD = b * oS0 + d * oS2;
    const LongType siBD = b * siS0 + d * siS1;
    const LongType soBD = b * soS0 + d * soS1;

    S sReg[7];
    if (stateIn != nullptr) {
        for (LongType s = 0; s < stateLen; ++s) {
            sReg[s] = stateIn[siBD + s * siS2];
        }
    } else {
        for (LongType s = 0; s < stateLen; ++s) {
            sReg[s] = static_cast<S>(0);
        }
    }

    X xReg[8];
    for (LongType t = 0; t < L; ++t) {
        xReg[t] = x[xBD + t * xS1];
    }

    // 1. Causal convolution over t = 0..L-1 (exact same reproducible order as causalConv1dKernel).
    AccT hist[8];
    for (LongType kk = 1; kk < K; ++kk) {
        hist[kk] = static_cast<AccT>(sReg[stateLen - kk]);
    }
    for (LongType t = 0; t < L; ++t) {
        hist[0] = static_cast<AccT>(xReg[t]);
        AccT sum = static_cast<AccT>(0);
        for (LongType kk = 0; kk < K; ++kk) {
            sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(wReg[kk], hist[kk]));
        }
        if (hasBias) {
            sum = reproducible::add<AccT>(sum, biasVal);
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        storeCausalConvOut<X, AccT>(out, outF32, oBD + t * oS1, sum);
        for (LongType kk = K - 1; kk > 0; --kk) {
            hist[kk] = hist[kk - 1];
        }
    }

    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        effectiveLen = actualLen[0];
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }

    // 2. Prefix history capture (when requested), directly from register-held xReg & sReg.
    if (prefixOut != nullptr && prefixW > 0) {
        const LongType activePrefixes = effectiveLen < prefixW ? effectiveLen : prefixW;
        const LongType pBD = b * pS1 + d * pS2;
        for (LongType mIdx = 0; mIdx < activePrefixes; ++mIdx) {
            const LongType m = mIdx + 1;
            const LongType pBase = mIdx * pS0 + pBD;
            for (LongType kk = 0; kk < stateLen; ++kk) {
                const LongType srcT = m - stateLen + kk;
                S val = static_cast<S>(0);
                if (srcT >= 0) {
                    val = static_cast<S>(xReg[srcT]);
                } else {
                    const LongType stateIdx = stateLen + srcT;
                    if (stateIdx >= 0) val = sReg[stateIdx];
                }
                prefixOut[pBase + kk * pS3] = val;
            }
        }
        for (LongType mIdx = activePrefixes; mIdx < prefixW; ++mIdx) {
            const LongType pBase = mIdx * pS0 + pBD;
            for (LongType kk = 0; kk < stateLen; ++kk) {
                prefixOut[pBase + kk * pS3] = static_cast<S>(0);
            }
        }
    }

    // 3. Final conv state update directly from register-held xReg & sReg (in-place safe).
    for (LongType kk = 0; kk < stateLen; ++kk) {
        const LongType srcT = effectiveLen - stateLen + kk;
        S val = static_cast<S>(0);
        if (srcT >= 0) {
            val = static_cast<S>(xReg[srcT]);
        } else {
            const LongType stateIdx = stateLen + srcT;
            if (stateIdx >= 0) val = sReg[stateIdx];
        }
        stateOut[soBD + kk * soS2] = val;
    }
}

template <typename W, typename AccT>
SD_DEVICE SD_INLINE void loadCausalConvWeight4(
    const W* __restrict__ weight,
    const LongType wBase,
    const LongType wDimStride,
    AccT& w0, AccT& w1, AccT& w2, AccT& w3) {
    if (wDimStride == 1) {
        const W* wPtr = weight + wBase;
        if constexpr (std::is_same<W, float>::value) {
            if ((reinterpret_cast<uintptr_t>(wPtr) & 15u) == 0u) {
                const float4 v = *reinterpret_cast<const float4*>(wPtr);
                w3 = static_cast<AccT>(v.x);
                w2 = static_cast<AccT>(v.y);
                w1 = static_cast<AccT>(v.z);
                w0 = static_cast<AccT>(v.w);
                return;
            }
        } else if constexpr (sizeof(W) == 2) {
            if ((reinterpret_cast<uintptr_t>(wPtr) & 7u) == 0u) {
                const uint2 raw = *reinterpret_cast<const uint2*>(wPtr);
                W tmp[4];
                memcpy(tmp, &raw, sizeof(tmp));
                w3 = static_cast<AccT>(tmp[0]);
                w2 = static_cast<AccT>(tmp[1]);
                w1 = static_cast<AccT>(tmp[2]);
                w0 = static_cast<AccT>(tmp[3]);
                return;
            }
        }
        w3 = static_cast<AccT>(wPtr[0]);
        w2 = static_cast<AccT>(wPtr[1]);
        w1 = static_cast<AccT>(wPtr[2]);
        w0 = static_cast<AccT>(wPtr[3]);
        return;
    }
    w3 = static_cast<AccT>(weight[wBase]);
    w2 = static_cast<AccT>(weight[wBase + wDimStride]);
    w1 = static_cast<AccT>(weight[wBase + 2 * wDimStride]);
    w0 = static_cast<AccT>(weight[wBase + 3 * wDimStride]);
}

// Register-resident K == 4 specialization of causalConv1dWindowFusedKernel:
// eliminates all runtime-indexed local arrays (wReg/sReg/xReg/hist) so NVCC keeps
// weights, convolution history, and prefix/final state strictly in registers (zero
// local-memory spills), while preserving the exact reproducible::add/multiply order.
template <typename X, typename W, typename S>
SD_KERNEL void causalConv1dWindowFusedK4Kernel(
    const X* __restrict__ x,
    const W* __restrict__ weight,
    const X* __restrict__ bias,
    const S* stateIn,
    const LongType* __restrict__ actualLen,
    X* __restrict__ out,
    float* __restrict__ outF32,
    S* stateOut,
    S* __restrict__ prefixOut,
    const LongType prefixW,
    const LongType B, const LongType L, const LongType D,
    const int activation,
    const LongType xS0, const LongType xS1, const LongType xS2,
    const LongType wChanStride, const LongType wDimStride,
    const LongType biasStride,
    const LongType oS0, const LongType oS1, const LongType oS2,
    const LongType siS0, const LongType siS1, const LongType siS2,
    const LongType soS0, const LongType soS1, const LongType soS2,
    const LongType pS0, const LongType pS1, const LongType pS2, const LongType pS3) {

    using PromotedT = typename sd::math::promote_type3<X, W, S>::type;
    using AccT = typename simdOps::AggregateType<PromotedT>::type;

    const LongType row = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= B * D) return;

    const LongType b = (B == 1) ? 0 : (row / D);
    const LongType d = (B == 1) ? row : (row - b * D);

    AccT w0, w1, w2, w3;
    loadCausalConvWeight4<W, AccT>(weight, d * wChanStride, wDimStride, w0, w1, w2, w3);

    const bool hasBias = (bias != nullptr);
    const AccT biasVal = hasBias ? static_cast<AccT>(bias[d * biasStride]) : static_cast<AccT>(0);

    const LongType xBD = b * xS0 + d * xS2;
    const LongType oBD = b * oS0 + d * oS2;
    const LongType siBD = b * siS0 + d * siS1;
    const LongType soBD = b * soS0 + d * soS1;

    S st0 = static_cast<S>(0);
    S st1 = static_cast<S>(0);
    S st2 = static_cast<S>(0);
    if (stateIn != nullptr) {
        st0 = stateIn[siBD];
        st1 = stateIn[siBD + siS2];
        st2 = stateIn[siBD + 2 * siS2];
    }

    LongType effectiveLen = L;
    if (actualLen != nullptr) {
        effectiveLen = actualLen[0];
        if (effectiveLen < 0) effectiveLen = 0;
        if (effectiveLen > L) effectiveLen = L;
    }

    const LongType activePrefixes =
        (prefixOut != nullptr && prefixW > 0) ? (effectiveLen < prefixW ? effectiveLen : prefixW) : 0;
    const LongType pBD = (prefixOut != nullptr && prefixW > 0) ? (b * pS1 + d * pS2) : 0;

    AccT h1 = static_cast<AccT>(st2);
    AccT h2 = static_cast<AccT>(st1);
    AccT h3 = static_cast<AccT>(st0);

    S final0 = st0;
    S final1 = st1;
    S final2 = st2;

    for (LongType t = 0; t < L; ++t) {
        const X xRaw = x[xBD + t * xS1];
        const AccT xVal = static_cast<AccT>(xRaw);

        AccT sum = static_cast<AccT>(0);
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w0, xVal));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w1, h1));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w2, h2));
        sum = reproducible::add<AccT>(sum, reproducible::multiply<AccT>(w3, h3));
        if (hasBias) {
            sum = reproducible::add<AccT>(sum, biasVal);
        }
        if (activation == 1) {
            const AccT one = static_cast<AccT>(1);
            const AccT sigmoid = reproducible::divide<AccT>(
                one, reproducible::add<AccT>(one, reproducible::fastExp<AccT>(-sum)));
            sum = reproducible::multiply<AccT>(sum, sigmoid);
        }
        storeCausalConvOut<X, AccT>(out, outF32, oBD + t * oS1, sum);

        h3 = h2;
        h2 = h1;
        h1 = xVal;

        st0 = st1;
        st1 = st2;
        st2 = static_cast<S>(xRaw);

        if (t < activePrefixes) {
            const LongType pBase = t * pS0 + pBD;
            prefixOut[pBase] = st0;
            prefixOut[pBase + pS3] = st1;
            prefixOut[pBase + 2 * pS3] = st2;
        }
        if (t + 1 == effectiveLen) {
            final0 = st0;
            final1 = st1;
            final2 = st2;
        }
    }

    if (prefixOut != nullptr && activePrefixes < prefixW) {
        const S zeroS = static_cast<S>(0);
        for (LongType t = activePrefixes; t < prefixW; ++t) {
            const LongType pBase = t * pS0 + pBD;
            prefixOut[pBase] = zeroS;
            prefixOut[pBase + pS3] = zeroS;
            prefixOut[pBase + 2 * pS3] = zeroS;
        }
    }

    stateOut[soBD] = final0;
    stateOut[soBD + soS2] = final1;
    stateOut[soBD + 2 * soS2] = final2;
}

template <typename X, typename W, typename S>
static void launchCausalConv1d(
    const X* x, const W* weight, const X* bias, const S* stateIn,
    const LongType* actualLen,
    X* out, float* outF32, S* stateOut, S* prefixOut, LongType prefixW,
    LongType B, LongType L, LongType D, LongType K, LongType dilation, int activation,
    LongType xS0, LongType xS1, LongType xS2,
    LongType wChanStride, LongType wDimStride,
    LongType biasStride,
    LongType oS0, LongType oS1, LongType oS2,
    LongType siS0, LongType siS1, LongType siS2,
    LongType soS0, LongType soS1, LongType soS2,
    LongType pS0, LongType pS1, LongType pS2, LongType pS3,
    bool xOutDisjoint, bool xStateOutDisjoint, bool xPrefixDisjoint,
    cudaStream_t stream) {

    const LongType stateLen = (K - 1) * dilation;

    // Fast path 0: register-resident K == 4 decode/MTP window (1 <= L <= 8, dilation == 1)
    // eliminates local-memory array spills and handles both L == 1 (with or without prefix) and short windows.
    if (dilation == 1 && K == 4 && L >= 1 && L <= 8 && B * D > 0 &&
        xOutDisjoint && xStateOutDisjoint && xPrefixDisjoint) {
        const dim3 dims = causalConvItemDims("causal_conv1d", B * D);
        causalConv1dWindowFusedK4Kernel<X, W, S><<<dims.x, dims.y, dims.z, stream>>>(
            x, weight, bias, stateIn, actualLen, out, outF32, stateOut, prefixOut, prefixW,
            B, L, D, activation,
            xS0, xS1, xS2, wChanStride, wDimStride, biasStride,
            oS0, oS1, oS2, siS0, siS1, siS2, soS0, soS1, soS2,
            pS0, pS1, pS2, pS3);
        DebugHelper::checkGlobalErrorCode("causalConv1dWindowFusedK4Kernel failed");
        return;
    }

    // Fast path 1: single-step decode (L == 1, no prefix capture, K > 1, dilation == 1) fuses conv + state shift into one launch.
    if (dilation == 1 && L == 1 && prefixOut == nullptr && K > 1 && B * D > 0 && xOutDisjoint && xStateOutDisjoint) {
        const dim3 dims = causalConvItemDims("causal_conv1d", B * D);
        causalConv1dDecodeFusedKernel<X, W, S><<<dims.x, dims.y, dims.z, stream>>>(
            x, weight, bias, stateIn, actualLen, out, outF32, stateOut, B, D, K, activation,
            xS0, xS2, wChanStride, wDimStride, biasStride, oS0, oS2,
            siS0, siS1, siS2, soS0, soS1, soS2);
        DebugHelper::checkGlobalErrorCode("causalConv1dDecodeFusedKernel failed");
        return;
    }

    // Fast path 1b: short decode/MTP window (1 <= L <= 8, 2 <= K <= 8, dilation == 1) fuses conv + prefix capture + state update
    // into one launch instead of 2-3 separate kernels and eliminates 3x redundant global reads of x and stateIn.
    if (dilation == 1 && L >= 1 && L <= 8 && K >= 2 && K <= 8 && B * D > 0 && xOutDisjoint && xStateOutDisjoint && xPrefixDisjoint) {
        const dim3 dims = causalConvItemDims("causal_conv1d", B * D);
        causalConv1dWindowFusedKernel<X, W, S><<<dims.x, dims.y, dims.z, stream>>>(
            x, weight, bias, stateIn, actualLen, out, outF32, stateOut, prefixOut, prefixW,
            B, L, D, K, activation,
            xS0, xS1, xS2, wChanStride, wDimStride, biasStride,
            oS0, oS1, oS2, siS0, siS1, siS2, soS0, soS1, soS2,
            pS0, pS1, pS2, pS3);
        DebugHelper::checkGlobalErrorCode("causalConv1dWindowFusedKernel failed");
        return;
    }

    // Fast path 2: prefill / multi-step (L > 1, K <= 8, dilation == 1) with register-cached weights & sliding input window.
    // 1 channel per thread keeps register usage low (~24 regs, 100% occupancy) and yields exact 128-byte coalesced
    // warp loads/stores; TILE_T=32 for L>=256 cuts halo re-reads to 9.4% while maintaining 320..1280+ CTAs.
    if (dilation == 1 && L > 1 && K >= 1 && K <= 8 && B * D > 0 && xOutDisjoint) {
        bool vec4Dispatched = false;
        if constexpr (std::is_same<X, float>::value) {
            const bool canVec4F32 = (K == 4 && L >= 256 && outF32 == nullptr &&
                                     xS2 == 1 && oS2 == 1 &&
                                     (D & 3) == 0 && (xS0 & 3) == 0 && (xS1 & 3) == 0 &&
                                     (oS0 & 3) == 0 && (oS1 & 3) == 0 &&
                                     (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
                                     (reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
            if (canVec4F32) {
                constexpr LongType kTile32 = 32;
                const LongType numTimeTiles = (L + kTile32 - 1) / kTile32;
                const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * (D >> 2));
                causalConv1dPrefillTiledK4Vec4F32Kernel<W, S, static_cast<int>(kTile32)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                    x, weight, bias, stateIn, out, B, L, D, numTimeTiles, activation,
                    xS0, xS1, wChanStride, wDimStride, biasStride, oS0, oS1, siS0, siS1, siS2);
                DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledK4Vec4F32Kernel failed");
                vec4Dispatched = true;
            }
        } else if constexpr (std::is_same<X, bfloat16>::value || std::is_same<X, float16>::value) {
            const bool outAlignedOk = (outF32 != nullptr)
                ? ((reinterpret_cast<uintptr_t>(outF32) & 15u) == 0u)
                : ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
            const bool canVec4T16 = (K == 4 && L >= 128 &&
                                     xS2 == 1 && oS2 == 1 &&
                                     (D & 3) == 0 && (xS0 & 3) == 0 && (xS1 & 3) == 0 &&
                                     (oS0 & 3) == 0 && (oS1 & 3) == 0 &&
                                     (reinterpret_cast<uintptr_t>(x) & 7u) == 0u &&
                                     outAlignedOk);
            if (canVec4T16) {
                if (L >= 512) {
                    constexpr LongType kTile64 = 64;
                    const LongType numTimeTiles = (L + kTile64 - 1) / kTile64;
                    const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * (D >> 2));
                    causalConv1dPrefillTiledK4Vec4T16Kernel<X, W, S, static_cast<int>(kTile64)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                        x, weight, bias, stateIn, out, outF32, B, L, D, numTimeTiles, activation,
                        xS0, xS1, wChanStride, wDimStride, biasStride, oS0, oS1, siS0, siS1, siS2);
                } else {
                    constexpr LongType kTile32 = 32;
                    const LongType numTimeTiles = (L + kTile32 - 1) / kTile32;
                    const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * (D >> 2));
                    causalConv1dPrefillTiledK4Vec4T16Kernel<X, W, S, static_cast<int>(kTile32)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                        x, weight, bias, stateIn, out, outF32, B, L, D, numTimeTiles, activation,
                        xS0, xS1, wChanStride, wDimStride, biasStride, oS0, oS1, siS0, siS1, siS2);
                }
                DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledK4Vec4T16Kernel failed");
                vec4Dispatched = true;
            }
        }
        if (vec4Dispatched) {
            // Already dispatched via 128-bit streaming Vec4 F32 K=4 prefill kernel.
        } else if (K == 4 && L >= 512) {
            constexpr LongType kTile64 = 64;
            const LongType numTimeTiles = (L + kTile64 - 1) / kTile64;
            const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * D);
            causalConv1dPrefillTiledK4Kernel<X, W, S, static_cast<int>(kTile64)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                x, weight, bias, stateIn, out, outF32, B, L, D, numTimeTiles, activation,
                xS0, xS1, xS2, wChanStride, wDimStride, biasStride, oS0, oS1, oS2, siS0, siS1, siS2);
            DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledK4Kernel failed");
        } else if (K == 4 && L >= 256) {
            constexpr LongType kTile32 = 32;
            const LongType numTimeTiles = (L + kTile32 - 1) / kTile32;
            const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * D);
            causalConv1dPrefillTiledK4Kernel<X, W, S, static_cast<int>(kTile32)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                x, weight, bias, stateIn, out, outF32, B, L, D, numTimeTiles, activation,
                xS0, xS1, xS2, wChanStride, wDimStride, biasStride, oS0, oS1, oS2, siS0, siS1, siS2);
            DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledK4Kernel failed");
        } else {
            constexpr LongType kTileT = 16;
            const LongType numTimeTiles = (L + kTileT - 1) / kTileT;
            const dim3 convDims = causalConvItemDims("causal_conv1d", B * numTimeTiles * D);
            if (K == 4) {
                causalConv1dPrefillTiledK4Kernel<X, W, S, static_cast<int>(kTileT)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                    x, weight, bias, stateIn, out, outF32, B, L, D, numTimeTiles, activation,
                    xS0, xS1, xS2, wChanStride, wDimStride, biasStride, oS0, oS1, oS2, siS0, siS1, siS2);
                DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledK4Kernel failed");
            } else {
                causalConv1dPrefillTiledKernel<X, W, S, static_cast<int>(kTileT)><<<convDims.x, convDims.y, convDims.z, stream>>>(
                    x, weight, bias, stateIn, out, outF32, B, L, D, K, numTimeTiles, activation,
                    xS0, xS1, xS2, wChanStride, wDimStride, biasStride, oS0, oS1, oS2, siS0, siS1, siS2);
                DebugHelper::checkGlobalErrorCode("causalConv1dPrefillTiledKernel failed");
            }
        }
    } else {
        // The named geometry was validated by the public entry before the bracket opened; the same helper call re-derives it.
        const dim3 convDims = causalConvItemDims("causal_conv1d", B * L * D);
        causalConv1dKernel<X, W, S><<<convDims.x, convDims.y, convDims.z, stream>>>(
            x, weight, bias, stateIn, out, outF32, B, L, D, K, dilation, activation,
            xS0, xS1, xS2, wChanStride, wDimStride, biasStride, oS0, oS1, oS2, siS0, siS1, siS2);
        DebugHelper::checkGlobalErrorCode("causalConv1dKernel failed");
    }

    // Every reader of stateIn runs before the state update writes stateOut, which may be stateIn itself
    // (ArrayByteOverlap::IN_PLACE): the convolution above, then the prefix history capture, then the update, in stream
    // order.
    if (prefixOut != nullptr) {
        const LongType prefixTotal = prefixW * B * D * stateLen;
        if (prefixTotal > 0) {
            const dim3 prefixDims = causalConvItemDims("causal_conv1d", prefixTotal);
            convPrefixHistoryKernel<X, S><<<prefixDims.x, prefixDims.y, prefixDims.z, stream>>>(
                x, stateIn, actualLen, prefixOut, prefixW, B, L, D, stateLen,
                xS0, xS1, xS2, siS0, siS1, siS2, pS0, pS1, pS2, pS3);
            DebugHelper::checkGlobalErrorCode("convPrefixHistoryKernel failed");
        }
    }

    // One thread per (batch, channel) row (convStateUpdateKernel).
    if (stateLen > 0 && B * D > 0) {
        const dim3 stateDims = causalConvItemDims("causal_conv1d", B * D);
        convStateUpdateKernel<X, S><<<stateDims.x, stateDims.y, stateDims.z, stream>>>(
            x, stateIn, actualLen, stateOut, B, L, D, stateLen,
            xS0, xS1, xS2, siS0, siS1, siS2, soS0, soS1, soS2);
        DebugHelper::checkGlobalErrorCode("convStateUpdateKernel failed");
    }
}

// No explicit instantiation needed — the selector below instantiates this file-local launcher.

template <typename X, typename W, typename S>
static void launchCausalConv1dFromArrays(
    LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
    NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
    NDArray* prefixOut, int activation, int wFormat, LongType dilation) {
    const auto B = x->sizeAt(0);
    const auto L = x->sizeAt(1);
    const auto D = x->sizeAt(2);
    const auto K = (wFormat == 0) ? weight->sizeAt(1) : weight->sizeAt(0);
    const LongType wChanStride = (wFormat == 0) ? weight->strideAt(0) : weight->strideAt(1);
    const LongType wDimStride = (wFormat == 0) ? weight->strideAt(1) : weight->strideAt(0);

    LongType siS0 = 0, siS1 = 0, siS2 = 0;
    if (stateIn != nullptr) {
        siS0 = stateIn->strideAt(0);
        siS1 = stateIn->strideAt(1);
        siS2 = stateIn->strideAt(2);
    }
    LongType pS0 = 0, pS1 = 0, pS2 = 0, pS3 = 0;
    if (prefixOut != nullptr) {
        pS0 = prefixOut->strideAt(0);
        pS1 = prefixOut->strideAt(1);
        pS2 = prefixOut->strideAt(2);
        pS3 = prefixOut->strideAt(3);
    }

    const bool xOutDisjoint = classifyArrayByteOverlap(x, output) == ArrayByteOverlap::DISJOINT;
    const bool xStateOutDisjoint =
        stateOut == nullptr || classifyArrayByteOverlap(x, stateOut) == ArrayByteOverlap::DISJOINT;
    const bool xPrefixDisjoint =
        prefixOut == nullptr || classifyArrayByteOverlap(x, prefixOut) == ArrayByteOverlap::DISJOINT;

    const bool emitFloat32Out = (output->dataType() == DataType::FLOAT32 && x->dataType() != DataType::FLOAT32);
    if (!emitFloat32Out && output->dataType() != x->dataType()) {
        THROW_EXCEPTION("causalConv1d: output dtype must match activation dtype (or FLOAT32 for HALF/BFLOAT16)");
    }

    launchCausalConv1d<X, W, S>(
        reinterpret_cast<const X*>(x->specialBuffer()),
        reinterpret_cast<const W*>(weight->specialBuffer()),
        bias ? reinterpret_cast<const X*>(bias->specialBuffer()) : nullptr,
        stateIn ? reinterpret_cast<const S*>(stateIn->specialBuffer()) : nullptr,
        actualLen ? reinterpret_cast<const LongType*>(actualLen->specialBuffer()) : nullptr,
        emitFloat32Out ? nullptr : reinterpret_cast<X*>(output->specialBuffer()),
        emitFloat32Out ? reinterpret_cast<float*>(output->specialBuffer()) : nullptr,
        reinterpret_cast<S*>(stateOut->specialBuffer()),
        prefixOut != nullptr ? reinterpret_cast<S*>(prefixOut->specialBuffer()) : nullptr,
        prefixOut != nullptr ? prefixOut->sizeAt(0) : 0,
        B, L, D, K, dilation, activation,
        x->strideAt(0), x->strideAt(1), x->strideAt(2),
        wChanStride, wDimStride,
        bias != nullptr ? bias->strideAt(0) : 0,
        output->strideAt(0), output->strideAt(1), output->strideAt(2),
        siS0, siS1, siS2,
        stateOut->strideAt(0), stateOut->strideAt(1), stateOut->strideAt(2),
        pS0, pS1, pS2, pS3,
        xOutDisjoint, xStateOutDisjoint, xPrefixDisjoint,
        *context->getCudaStream());
}

void causalConv1d(LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
                   NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
                   int activation, int wFormat, LongType dilation) {
    causalConv1dWithPrefix(context, x, weight, bias, stateIn, actualLen,
                           output, stateOut, nullptr, activation, wFormat, dilation);
}

void causalConv1dWithPrefix(LaunchContext* context, NDArray* x, NDArray* weight, NDArray* bias,
                            NDArray* stateIn, NDArray* actualLen, NDArray* output, NDArray* stateOut,
                            NDArray* prefixOut, int activation, int wFormat, LongType dilation) {
    if (prefixOut != nullptr && actualLen == nullptr) {
        THROW_EXCEPTION("causalConv1dWithPrefix: prefix capture requires an actualLen input");
    }
    if (dilation < 1) {
        THROW_EXCEPTION("causalConv1d: dilation must be >= 1");
    }
    const auto K = (wFormat == 0) ? weight->sizeAt(1) : weight->sizeAt(0);
    const LongType stateLen = (K - 1) * dilation;
    // The storage contract, on the bytes each view addresses (array/ArrayByteOverlap.h, ADR-0141). Every kernel reads
    // and writes each operand through its own strides, so two views of one buffer that share no byte -- disjoint
    // interleavings included -- are independent. The former flat [specialBuffer(), + length * width) test refused
    // those, admitted two different views starting at one address, and was skipped for stateIn / stateOut whenever a
    // prefix output was present.
    if (prefixOut != nullptr) {
        // Prefix snapshots share no byte with the retained history, the incoming history or the activations.
        if (prefixOut->rankOf() != 4 || prefixOut->sizeAt(1) != x->sizeAt(0)
                || prefixOut->sizeAt(2) != x->sizeAt(2) || prefixOut->sizeAt(3) != stateLen
                || prefixOut->sizeAt(0) < x->sizeAt(1)) {
            THROW_EXCEPTION("causalConv1dWithPrefix: prefixOut capacity/layout mismatch for [W,B,D,(K-1)*dilation]");
        }
        const bool aliasesStateIn =
            stateIn != nullptr && classifyArrayByteOverlap(stateIn, prefixOut) != ArrayByteOverlap::DISJOINT;
        const bool aliasesStateOut = classifyArrayByteOverlap(stateOut, prefixOut) != ArrayByteOverlap::DISJOINT;
        const bool aliasesOutput = classifyArrayByteOverlap(output, prefixOut) != ArrayByteOverlap::DISJOINT;
        if (aliasesStateIn || aliasesStateOut || aliasesOutput) {
            THROW_EXCEPTION("causalConv1dWithPrefix: prefixOut must not overlap stateIn, stateOut, or output");
        }
    }
    // stateIn / stateOut, with or without a prefix output: the SAME view is in-place history reuse (every reader of
    // stateIn runs before the update, and the update walks each row's slots in ascending order; launchCausalConv1d);
    // any other sharing has no defined result.
    if (stateIn != nullptr && classifyArrayByteOverlap(stateIn, stateOut) == ArrayByteOverlap::MAY_OVERLAP) {
        THROW_EXCEPTION("causalConv1d: stateIn partially overlaps stateOut");
    }
    // Named geometry is validated before the bracket opens; the launchers re-derive the identical dims.
    (void)causalConvItemDims("causal_conv1d", x->sizeAt(0) * x->sizeAt(1) * x->sizeAt(2));
    // The state update: one thread per (batch, channel) row.
    (void)causalConvItemDims("causal_conv1d", stateLen > 0 ? x->sizeAt(0) * x->sizeAt(2) : 0);
    if (prefixOut != nullptr)
        (void)causalConvItemDims("causal_conv1d", prefixOut->sizeAt(0) * x->sizeAt(0) * x->sizeAt(2) * stateLen);

    NDArray::prepareSpecialUse({output, stateOut}, {x, weight, bias, actualLen});
    if (stateIn != nullptr) NDArray::prepareSpecialUse({}, {stateIn});
    // prefixOut is fully written (live slots < effectiveLen hold history, tail slots [effectiveLen, W) are zero-filled).
    if (prefixOut != nullptr) NDArray::prepareSpecialUse({prefixOut}, {});

    const auto stateType = stateIn != nullptr ? stateIn->dataType() : x->dataType();
    BUILD_TRIPLE_SELECTOR(
        x->dataType(), weight->dataType(), stateType, launchCausalConv1dFromArrays,
        (context, x, weight, bias, stateIn, actualLen, output, stateOut, prefixOut, activation, wFormat, dilation),
        SD_FLOAT_TYPES, SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    NDArray::registerSpecialUse({output, stateOut}, {x, weight, bias, actualLen});
    if (stateIn != nullptr) NDArray::registerSpecialUse({}, {stateIn});
    if (prefixOut != nullptr) NDArray::registerSpecialUse({prefixOut}, {});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
