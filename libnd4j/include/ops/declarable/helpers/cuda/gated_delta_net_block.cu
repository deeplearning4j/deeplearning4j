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

#include <cuda_runtime.h>
#include <execution/cuda/LaunchDims.h>
#include <system/type_boilerplate.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <math/templatemath.h>
#include <types/float16.h>
#include <ops/declarable/helpers/gated_delta_net_block.h>
#include <ops/declarable/helpers/gated_delta_rule.h>
#include <ops/declarable/helpers/causal_conv1d.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

namespace sd {
namespace ops {
namespace helpers {

// Named geometry for a one-block-per-item kernel: x = grid cap, y = block, z = shared-memory floor (LaunchDims.h).
// The kernel does not stride over blocks and block-reduces, so an environment-overridden axis it cannot honour is
// rejected here (fail closed, never clamped) -- before any prepareSpecialUse bracket opens.
static dim3 namedBlockDims(const char* key, LongType blocks, int minBlock, int maxBlock, int quantum) {
  const dim3 named = getLaunchDims(key);
  const int block = static_cast<int>(named.y);
  if (block < minBlock || block > maxBlock || block % quantum != 0)
    THROW_EXCEPTION((std::string(key) + ": block " + std::to_string(block) + " must be a multiple of " +
                     std::to_string(quantum) + " in [" + std::to_string(minBlock) + ", " + std::to_string(maxBlock) +
                     "]").c_str());
  if (static_cast<int>(named.z) < 0 || named.z > 48u * 1024u)
    THROW_EXCEPTION((std::string(key) + ": shared-memory floor " + std::to_string(static_cast<int>(named.z)) +
                     " must be in [0, 49152]").c_str());
  if (blocks > static_cast<LongType>(named.x))
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(named.x) + " does not cover " +
                     std::to_string(blocks) + " blocks; the kernel maps one block per item and does not stride")
                        .c_str());
  return dim3(static_cast<unsigned int>(blocks), named.y, named.z);
}

// One thread per item (guarded by idx < n, no stride): the named grid cap must cover ceil(n / block). getGridStrideLaunchDims validates every
// axis of the named key (environment overrides included); the check below rejects a cap that would silently leave items unprocessed.
static dim3 gdnBlockItemDims(const char* key, LongType n) {
  const dim3 dims = getGridStrideLaunchDims(key, n);
  if (n > 0 && static_cast<LongType>(dims.x) * static_cast<LongType>(dims.y) < n)
    THROW_EXCEPTION((std::string(key) + ": grid cap " + std::to_string(dims.x) + " x block " + std::to_string(dims.y) +
                     " does not cover " + std::to_string(n) + " items; the kernel maps one thread per item and does not stride")
                        .c_str());
  return dims;
}

// Accumulator type: double when T=double for precision, float otherwise
// (float for half keeps FP16 overflow-safety in exp/normSq accumulation).
template <typename T>
struct AccType { using type = float; };
template <>
struct AccType<double> { using type = double; };

template <typename T>
SD_KERNEL void sigmoidKernel(T* __restrict__ data, const LongType len) {
    using AccT = typename AccType<T>::type;
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) return;
    // Compute in AccT (float for half/float, double for double) to prevent FP16 overflow in exp
    AccT val = static_cast<AccT>(data[idx]);
    data[idx] = static_cast<T>(static_cast<AccT>(1) / (static_cast<AccT>(1) + sd::math::sd_exp<AccT, AccT>(-val)));
}

template <typename T>
SD_KERNEL void l2NormalizeKernel(T* __restrict__ k, const LongType totalVecs, const LongType headDimK) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= totalVecs) return;

    using AccT = typename AccType<T>::type;
    T* base = k + idx * headDimK;
    // Accumulate in AccT (float for half/float, double for double) to prevent FP16 overflow for large headDimK
    AccT normSq = static_cast<AccT>(0);
    for (LongType dk = 0; dk < headDimK; ++dk) {
        AccT val = static_cast<AccT>(base[dk]);
        normSq += val * val;
    }
    AccT invNorm = static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(normSq + static_cast<AccT>(1e-12));
    for (LongType dk = 0; dk < headDimK; ++dk)
        base[dk] = static_cast<T>(static_cast<AccT>(base[dk]) * invNorm);
}

// Warp-cooperative L2 normalization: 1 warp (32 lanes) per vector, 100% coalesced loads/writes
// and register-cached single-load fast path for headDimK <= 256 (float) / 128 (double).
template <typename T>
SD_KERNEL void l2NormalizeWarpKernel(T* __restrict__ k, const LongType totalVecs, const LongType headDimK) {
    using AccT = typename AccType<T>::type;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const LongType warpGlobal = (static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const LongType totalWarps = (static_cast<LongType>(gridDim.x) * blockDim.x) >> 5;
    constexpr int kRegCache = std::is_same<AccT, double>::value ? 4 : 8;
    const bool useRegCache = (headDimK <= static_cast<LongType>(kRegCache) * 32);

    for (LongType vec = warpGlobal; vec < totalVecs; vec += totalWarps) {
        T* base = k + vec * headDimK;
        if (useRegCache) {
            AccT vals[kRegCache];
            int nVals = 0;
            AccT normSq = static_cast<AccT>(0);
            for (LongType dk = lane; dk < headDimK; dk += 32) {
                const AccT val = static_cast<AccT>(base[dk]);
                vals[nVals++] = val;
                normSq += val * val;
            }
            normSq = sd::device::warpReduceSum(normSq);
            normSq = __shfl_sync(0xffffffffu, normSq, 0);
            const AccT invNorm = static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(normSq + static_cast<AccT>(1e-12));
            int c = 0;
            for (LongType dk = lane; dk < headDimK; dk += 32, ++c) {
                base[dk] = static_cast<T>(vals[c] * invNorm);
            }
        } else {
            AccT normSq = static_cast<AccT>(0);
            for (LongType dk = lane; dk < headDimK; dk += 32) {
                const AccT val = static_cast<AccT>(base[dk]);
                normSq += val * val;
            }
            normSq = sd::device::warpReduceSum(normSq);
            normSq = __shfl_sync(0xffffffffu, normSq, 0);
            const AccT invNorm = static_cast<AccT>(1) / sd::math::sd_sqrt<AccT, AccT>(normSq + static_cast<AccT>(1e-12));
            for (LongType dk = lane; dk < headDimK; dk += 32) {
                base[dk] = static_cast<T>(static_cast<AccT>(base[dk]) * invNorm);
            }
        }
    }
}

// Element-parallel coalesced QKV split: 1 thread per element across [BL * numHeads * (2*headDimK + headDimV)].
template <typename T>
SD_KERNEL void qkvSplitElemKernel(
    const T* __restrict__ qkv, T* __restrict__ q, T* __restrict__ k, T* __restrict__ v,
    const LongType totalElems, const LongType headDimK, const LongType headDimV, const LongType perHead) {

    const LongType step = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType flat = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
         flat < totalElems;
         flat += step) {
        const LongType bh = flat / perHead;
        const LongType inHead = flat - bh * perHead;
        const T val = qkv[flat];
        if (inHead < headDimK) {
            q[bh * headDimK + inHead] = val;
        } else if (inHead < 2 * headDimK) {
            k[bh * headDimK + (inHead - headDimK)] = val;
        } else {
            v[bh * headDimV + (inHead - 2 * headDimK)] = val;
        }
    }
}

template <typename T>
SD_KERNEL void gdnRmsNormKernel(T* __restrict__ data, const LongType numRows, const LongType rowLen, const typename AccType<T>::type eps) {
    using AccT = typename AccType<T>::type;

    const LongType row = blockIdx.x;
    if (row >= numRows) return;

    extern __shared__ char sharedMem[];
    AccT* sdata = reinterpret_cast<AccT*>(sharedMem);

    T* rowPtr = data + row * rowLen;
    constexpr int kRegCache = std::is_same<AccT, double>::value ? 8 : 16;

    if (rowLen <= static_cast<LongType>(kRegCache) * static_cast<LongType>(blockDim.x)) {
        AccT vals[kRegCache];
        int nVals = 0;
        AccT threadSumSq = static_cast<AccT>(0);
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
            const AccT val = static_cast<AccT>(rowPtr[i]);
            vals[nVals++] = val;
            threadSumSq += val * val;
        }
        const AccT sumSq = sd::device::blockAllReduceSum(threadSumSq, sdata);
        const AccT invRms = static_cast<AccT>(1) /
                            sd::math::sd_sqrt<AccT, AccT>(sumSq / static_cast<AccT>(rowLen) + static_cast<AccT>(eps));
        int c = 0;
        for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x, ++c) {
            rowPtr[i] = static_cast<T>(vals[c] * invRms);
        }
        return;
    }

    AccT threadSumSq = static_cast<AccT>(0);
    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x) {
        AccT val = static_cast<AccT>(rowPtr[i]);
        threadSumSq += val * val;
    }

    // Block-reduce sum-of-squares (result broadcast to all threads)
    AccT sumSq = sd::device::blockAllReduceSum(threadSumSq, sdata);
    AccT invRms = static_cast<AccT>(1) /
                  sd::math::sd_sqrt<AccT, AccT>(sumSq / static_cast<AccT>(rowLen) + static_cast<AccT>(eps));

    for (LongType i = threadIdx.x; i < rowLen; i += blockDim.x)
        rowPtr[i] = static_cast<T>(static_cast<AccT>(rowPtr[i]) * invRms);
}

// Type-erased launchers: one instantiation per rendered floating type (BUILD_SINGLE_TEMPLATE below), selected by
// BUILD_SINGLE_SELECTOR in gatedDeltaNetBlock. `dims` come from the named keys validated at the top of that function.
template <typename T>
static void gdnQkvSplitLaunch(const cudaStream_t* stream, const void* qkv, void* q, void* k, void* v,
                              LongType BL, LongType numHeads, LongType headDimK, LongType headDimV, LongType qkvDim,
                              dim3 dims) {
    const LongType totalElems = BL * qkvDim;
    const LongType perHead = 2 * headDimK + headDimV;
    if (totalElems <= 0 || perHead <= 0) return;
    qkvSplitElemKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(
        reinterpret_cast<const T*>(qkv), reinterpret_cast<T*>(q), reinterpret_cast<T*>(k), reinterpret_cast<T*>(v),
        totalElems, headDimK, headDimV, perHead);
}

BUILD_SINGLE_TEMPLATE(void gdnQkvSplitLaunch,
                      (const cudaStream_t* stream, const void* qkv, void* q, void* k, void* v,
                       LongType BL, LongType numHeads, LongType headDimK, LongType headDimV, LongType qkvDim,
                       dim3 dims),
                      SD_FLOAT_TYPES);

template <typename T>
static void gdnSigmoidLaunch(const cudaStream_t* stream, void* data, LongType len, dim3 dims) {
    sigmoidKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(reinterpret_cast<T*>(data), len);
}

BUILD_SINGLE_TEMPLATE(void gdnSigmoidLaunch,
                      (const cudaStream_t* stream, void* data, LongType len, dim3 dims),
                      SD_FLOAT_TYPES);

template <typename T>
static void gdnL2NormalizeLaunch(const cudaStream_t* stream, void* k, LongType totalVecs, LongType headDimK, dim3 dims) {
    if (totalVecs <= 0 || headDimK <= 0) return;
    if (dims.y >= 32 && (dims.y & 31) == 0) {
        const LongType warpsPerBlock = static_cast<LongType>(dims.y >> 5);
        const LongType neededBlocks = (totalVecs + warpsPerBlock - 1) / warpsPerBlock;
        const unsigned int warpGrid = neededBlocks < static_cast<LongType>(dims.x)
            ? static_cast<unsigned int>(neededBlocks > 0 ? neededBlocks : 1)
            : dims.x;
        l2NormalizeWarpKernel<T><<<warpGrid, dims.y, dims.z, *stream>>>(reinterpret_cast<T*>(k), totalVecs, headDimK);
    } else {
        l2NormalizeKernel<T><<<dims.x, dims.y, dims.z, *stream>>>(reinterpret_cast<T*>(k), totalVecs, headDimK);
    }
}

BUILD_SINGLE_TEMPLATE(void gdnL2NormalizeLaunch,
                      (const cudaStream_t* stream, void* k, LongType totalVecs, LongType headDimK, dim3 dims),
                      SD_FLOAT_TYPES);

template <typename T>
static void gdnRmsNormLaunch(const cudaStream_t* stream, void* data, LongType BL, LongType hdv, double eps, dim3 dims) {
    using AccT = typename AccType<T>::type;
    // The derived tier is clamped to the named block cap (dims.y, default 1024 = the largest tier).
    int tpb = 256;
    if (hdv > 256) tpb = 512;
    if (hdv > 512) tpb = 1024;
    if (tpb > static_cast<int>(dims.y)) tpb = static_cast<int>(dims.y);
    const int numWarps = (tpb + 31) / 32;
    const size_t sharedMemSize = std::max<size_t>(numWarps * sizeof(AccT), dims.z);
    gdnRmsNormKernel<T><<<dims.x, tpb, sharedMemSize, *stream>>>(reinterpret_cast<T*>(data), BL, hdv,
                                                                static_cast<AccT>(eps));
}

BUILD_SINGLE_TEMPLATE(void gdnRmsNormLaunch,
                      (const cudaStream_t* stream, void* data, LongType BL, LongType hdv, double eps, dim3 dims),
                      SD_FLOAT_TYPES);

void gatedDeltaNetBlock(LaunchContext* context,
                         NDArray* x, NDArray* Wqkv, NDArray* Wbeta, NDArray* Wgate,
                         NDArray* Wout, NDArray* convWeight, NDArray* convBias,
                         NDArray* stateIn,
                         NDArray* output, NDArray* recurrentStateOut, NDArray* convStateOut,
                         int numHeads, int headDimK, int headDimV, double rmsEps) {
    const auto B = x->sizeAt(0);
    const auto L = x->sizeAt(1);
    const auto D = x->sizeAt(2);
    const LongType BL = B * L;

    auto stream = context->getCudaStream();
    auto dtype = x->dataType();

    // Every THROW precedes the first allocation and the first bracket. An unsupported dtype used to launch nothing yet
    // still register its writes.
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("gatedDeltaNetBlock: unsupported data type (need a floating-point type)");
    }
    const LongType hdv = static_cast<LongType>(numHeads) * headDimV;
    const LongType qkvDim = static_cast<LongType>(numHeads) * (2 * headDimK + headDimV);
    const dim3 splitDims = getGridStrideLaunchDims("gated_delta_net_block_map", BL * qkvDim);
    const dim3 sigmoidDims = gdnBlockItemDims("gated_delta_net_block_map", BL * numHeads);
    const dim3 l2Dims = getGridStrideLaunchDims("gated_delta_net_block_map", BL * numHeads * 32);
    const dim3 rmsDims = namedBlockDims("gated_delta_net_block_rms_norm", BL, 32, 1024, 32);

    // Causal conv1d + SiLU on x before linear projections
    std::vector<LongType> xConvShape = {B, L, D};
    auto xConv = new NDArray('c', xConvShape, dtype, context);
    causalConv1d(context, x, convWeight, convBias, nullptr, nullptr,
                 xConv, convStateOut, /*activation=SiLU*/1, /*wFormat=*/0);

    // Linear projections via cuBLAS (zero-copy views on freshly created dense C-order buffers)
    std::vector<LongType> xReshapeVec = {BL, D};
    auto xReshaped = xConv->reshape('c', xReshapeVec, false);
    auto qkvProjected = MmulHelper::mmul(xReshaped, Wqkv);
    auto betaProjected = MmulHelper::mmul(xReshaped, Wbeta);
    auto gateProjected = MmulHelper::mmul(xReshaped, Wgate);

    std::vector<LongType> bgShape = {B, L, static_cast<LongType>(numHeads)};
    auto betaReshaped = betaProjected->reshape('c', bgShape, false);
    auto gateReshaped = gateProjected->reshape('c', bgShape, false);

    std::vector<LongType> qkvReshapeVec = {B, L, qkvDim};
    auto qkvReshaped = qkvProjected->reshape('c', qkvReshapeVec, false);

    std::vector<LongType> qkShape = {B, L, static_cast<LongType>(numHeads), static_cast<LongType>(headDimK)};
    std::vector<LongType> vShape = {B, L, static_cast<LongType>(numHeads), static_cast<LongType>(headDimV)};
    auto Q = new NDArray('c', qkShape, dtype, context);
    auto Kmat = new NDArray('c', qkShape, dtype, context);
    auto V = new NDArray('c', vShape, dtype, context);

    // QKV split kernel
    NDArray::prepareSpecialUse({Q, Kmat, V}, {qkvReshaped});
    BUILD_SINGLE_SELECTOR(dtype, gdnQkvSplitLaunch,
                          (stream, qkvReshaped->specialBuffer(), Q->specialBuffer(), Kmat->specialBuffer(),
                           V->specialBuffer(), BL, numHeads, headDimK, headDimV, qkvDim, splitDims),
                          SD_FLOAT_TYPES);
    DebugHelper::checkGlobalErrorCode("qkvSplitKernel failed");
    NDArray::registerSpecialUse({Q, Kmat, V}, {qkvReshaped});

    // Sigmoid on beta
    const LongType betaLen = betaReshaped->lengthOf();
    NDArray::prepareSpecialUse({betaReshaped}, {betaReshaped});
    BUILD_SINGLE_SELECTOR(dtype, gdnSigmoidLaunch, (stream, betaReshaped->specialBuffer(), betaLen, sigmoidDims),
                          SD_FLOAT_TYPES);
    DebugHelper::checkGlobalErrorCode("sigmoidKernel failed");
    NDArray::registerSpecialUse({betaReshaped}, {betaReshaped});

    // L2-normalize K
    const LongType totalVecs = BL * numHeads;
    NDArray::prepareSpecialUse({Kmat}, {Kmat});
    BUILD_SINGLE_SELECTOR(dtype, gdnL2NormalizeLaunch, (stream, Kmat->specialBuffer(), totalVecs, headDimK, l2Dims),
                          SD_FLOAT_TYPES);
    DebugHelper::checkGlobalErrorCode("l2NormalizeKernel failed");
    NDArray::registerSpecialUse({Kmat}, {Kmat});

    // Gated delta rule recurrence (CUDA gatedDeltaRule requires dense row-major stateIn/stateOut)
    auto gdnOutput = new NDArray('c', vShape, dtype, context);
    std::vector<LongType> stateShape = {B, static_cast<LongType>(numHeads), static_cast<LongType>(headDimK),
                                        static_cast<LongType>(headDimV)};
    NDArray* stateInDense = nullptr;
    NDArray* stateInArg = stateIn;
    if (stateIn != nullptr && !shape::isDenseRowMajor(stateIn->shapeInfo())) {
        stateInDense = new NDArray('c', stateShape, dtype, context);
        stateInDense->assign(stateIn);
        stateInArg = stateInDense;
    }
    NDArray* stateOutDense = nullptr;
    NDArray* stateOutArg = recurrentStateOut;
    if (!shape::isDenseRowMajor(recurrentStateOut->shapeInfo())) {
        stateOutDense = new NDArray('c', stateShape, dtype, context);
        stateOutArg = stateOutDense;
    }
    gatedDeltaRule(context, Q, Kmat, V, betaReshaped, gateReshaped,
                   stateInArg, nullptr, gdnOutput, stateOutArg);
    if (stateOutDense != nullptr) {
        recurrentStateOut->assign(stateOutDense);
    }

    // RMSNorm on output
    std::vector<LongType> flatShape = {BL, hdv};
    auto gdnFlat = gdnOutput->reshape('c', flatShape, false);

    NDArray::prepareSpecialUse({gdnFlat}, {gdnFlat});
    {
        BUILD_SINGLE_SELECTOR(dtype, gdnRmsNormLaunch, (stream, gdnFlat->specialBuffer(), BL, hdv, rmsEps, rmsDims),
                              SD_FLOAT_TYPES);
        DebugHelper::checkGlobalErrorCode("gdnRmsNormKernel failed");
    }
    NDArray::registerSpecialUse({gdnFlat}, {gdnFlat});

    // Output projection via cuBLAS
    auto finalOutput = MmulHelper::mmul(gdnFlat, Wout);
    std::vector<LongType> finalReshapeVec = {B, L, D};
    auto finalReshaped = finalOutput->reshape('c', finalReshapeVec, false);
    output->assign(finalReshaped);

    // Retire zero-copy views before their owning parents, and retire owning buffers on the stream via
    // MmulHelper::deleteTemporary so storage is only freed after the enqueued kernels/GEMMs complete.
    MmulHelper::deleteTemporary(finalReshaped);
    MmulHelper::deleteTemporary(finalOutput);
    MmulHelper::deleteTemporary(gdnFlat);
    MmulHelper::deleteTemporary(gdnOutput);
    MmulHelper::deleteTemporary(stateOutDense);
    MmulHelper::deleteTemporary(stateInDense);
    MmulHelper::deleteTemporary(V);
    MmulHelper::deleteTemporary(Kmat);
    MmulHelper::deleteTemporary(Q);
    MmulHelper::deleteTemporary(qkvReshaped);
    MmulHelper::deleteTemporary(gateReshaped);
    MmulHelper::deleteTemporary(betaReshaped);
    MmulHelper::deleteTemporary(gateProjected);
    MmulHelper::deleteTemporary(betaProjected);
    MmulHelper::deleteTemporary(qkvProjected);
    MmulHelper::deleteTemporary(xReshaped);
    MmulHelper::deleteTemporary(xConv);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
