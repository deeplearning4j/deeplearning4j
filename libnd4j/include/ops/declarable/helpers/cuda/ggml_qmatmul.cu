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
// CUDA implementation of ggml_qmatmul — fused dequant-dot kernels.
//
// Grid: (N_blocks, M_blocks)  where N_blocks = ceil(N / WARP_PER_BLOCK) and
//       M_blocks  = M  (one block per output row m).
//
// GEMV / decode path (small M):
//   Each warp handles one output element (m, n).
//   Threads 0..31 each load their slice of the K-dimension packed block,
//   dequantize on-register, multiply with the activation, and warp-reduce.
//
// For larger M the kernel loops over M rows, reusing the loaded weight block.
// This is a correctness-first implementation; the GEMV (M=1) path is the
// performance target.
//

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_ggml_qmatmul)

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <ops/declarable/helpers/ggml_qmatmul.h>
#include <ops/declarable/helpers/ggml_dequantize.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/GgmlBlockDecodeTemplates.h>
#include <array/NDArray.h>
#include <helpers/DebugHelper.h>
#include <helpers/MmulHelper.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <types/float16.h>
#include <ops/declarable/helpers/cuda/device_primitives.cuh>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// ─── Q8_0 fused dequant+dot kernel ───────────────────────────────────────────
// Grid: (ceil(N/WARPS_PER_BLOCK), min(M, maxGridDimY))   Block: (32 * WARPS_PER_BLOCK)
// Each warp computes the (m,n) output elements of its column n, striding over the rows m by gridDim.y (a legal M
// exceeds the grid-y limit).
// numBlocks = K / 32

#define WARPS_PER_BLOCK_QMM 4

template <typename ActT, typename OutT>
SD_KERNEL static void ggmlQMatMulQ8_0Kernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * 34]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks)                    // K / 32
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    // warpId within block → which n we handle
    int warpId   = threadIdx.x / 32;
    int laneId   = threadIdx.x % 32;
    long long n  = (long long)blockIdx.x * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * 34;

    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block = wRow + b * 34;
            kernelspec::ggml::ScalarAccess access{block};
            const AccT weight =
                static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q8_0, laneId)));
            long long kIdx = b * 32 + laneId;
            const AccT av = (kIdx < K) ? static_cast<AccT>(aRow[kIdx]) : static_cast<AccT>(0);
            const AccT prod = av * weight;
            // Accumulate the 32 decoded products in exact ascending K order (matching CPU / ReferenceLane).
            for (int l = 0; l < 32; ++l) {
                const AccT laneProd = __shfl_sync(0xffffffffu, prod, l);
                if (laneId == 0) acc += laneProd;
            }
        }

        if (laneId == 0) {
            long long outIdx = m * N + n;
            out[outIdx] = static_cast<OutT>(acc);
        }
    }
}

// ─── Q4_K fused dequant+dot kernel ───────────────────────────────────────────
// numBlocks = K / 256.  Each block has 256 elements packed in 144 bytes.
// We assign 8 warps (256 threads) per (m,n) output element — each warp of
// 32 threads handles 32 elements of one half-chunk (64/2 each side per block).
//
// Simpler approach: one block per (m,n), one thread handles multiple elements.
// BLOCK_SIZE_THREADS = 128 (4 warps), each thread processes 2 elements per Q4_K block.

template <typename ActT, typename OutT>
SD_KERNEL static void ggmlQMatMulQ4KKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)   // K / 256
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * 144;
    int tid   = threadIdx.x;                // 0..blockDim.x-1
    int nThreads = blockDim.x;
    __shared__ AccT blockProd[256];

    // The rows m stride by gridDim.y (grid.y = min(M, maxGridDimY)); the trip count depends on blockIdx.y alone, so
    // every thread of the block runs the same iterations and reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block   = wRow + b * 144;
            kernelspec::ggml::ScalarAccess access{block};
            long long kBase = b * 256;

            // Parallel coalesced load + decode across threads; fold in exact ascending K order on tid == 0.
            for (int e = tid; e < 256; e += nThreads) {
                const AccT wVal =
                    static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q4_K, e)));
                long long kIdx = kBase + e;
                blockProd[e] = (kIdx < K) ? (static_cast<AccT>(aRow[kIdx]) * wVal) : static_cast<AccT>(0);
            }
            __syncthreads();
            if (tid == 0) {
                for (int e = 0; e < 256; ++e) {
                    acc += blockProd[e];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            out[m * N + n] = static_cast<OutT>(acc);
        }
    }
}

// ─── Q6_K fused dequant+dot kernel ───────────────────────────────────────────
// numBlocks = K / 256.  Block: 128 threads, each handles 2 elements per Q6_K block.

template <typename ActT, typename OutT>
SD_KERNEL static void ggmlQMatMulQ6KKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks)
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * 210;
    int tid     = threadIdx.x;
    int nThreads = blockDim.x;
    __shared__ AccT blockProd[256];

    // The rows m stride by gridDim.y (grid.y = min(M, maxGridDimY)); the trip count depends on blockIdx.y alone, so
    // every thread of the block runs the same iterations and reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;

        for (long long b = 0; b < numBlocks; ++b) {
            const uint8_t* block   = wRow + b * 210;
            kernelspec::ggml::ScalarAccess access{block};

            long long kBase = b * 256;

            // Parallel coalesced load + decode across threads; fold in exact ascending K order on tid == 0.
            for (int e = tid; e < 256; e += nThreads) {
                const AccT wVal =
                    static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, GGML_QUANT_Q6_K, e)));
                long long kIdx = kBase + e;
                blockProd[e] = (kIdx < K) ? (static_cast<AccT>(aRow[kIdx]) * wVal) : static_cast<AccT>(0);
            }
            __syncthreads();
            if (tid == 0) {
                for (int e = 0; e < 256; ++e) {
                    acc += blockProd[e];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            out[m * N + n] = static_cast<OutT>(acc);
        }
    }
}

// ─── generic kernels: every other GGML block format ──────────────────────────
// The format, its bytes per block and (for the block kernel) its elements per block are runtime arguments, and every
// weight is decoded through the one ggml::decode (GgmlBlockDecodeTemplates.h; the device tables hold the IQ grids).
// Each generic kernel keeps the reduction association of the dedicated kernels it generalizes, the association the
// rows state to the lanes (RowDispatchSelect.cpp's staged GEMM part, ADR-0184 decision 5):
//   - a 32-element format runs ggmlQMatMulWarpKernel, Q8_0's layout: one warp per column n, lane l folding the chain
//     k = b * 32 + l in ascending b, the 32 chains joined by one warpReduceSum;
//   - a 256-element format runs ggmlQMatMulBlockKernel, Q4_K / Q6_K's layout: one block per column n, thread t
//     folding the elements e = t (mod blockDim) of each block in ascending order, joined by blockReduceSum.
// Like the dedicated kernels, both stride over the rows m by gridDim.y (grid.y = min(M, maxGridDimY), INC-df93c3892d51).
// K is a whole number of blocks (the weights rule, helpers::ggmlQMatMulWeightsMismatch), so every index is in range.

template <typename ActT, typename OutT>
SD_KERNEL static void ggmlQMatMulWarpKernel(
    const ActT*    __restrict__ act,        // [M, K]
    const uint8_t* __restrict__ wBytes,     // [N * numBlocks * bytesPerBlock]
    OutT*          __restrict__ out,        // [M, N]
    long long M,
    long long N,
    long long K,
    long long numBlocks,                    // K / 32
    int format,
    int bytesPerBlock)
{
    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    int warpId   = threadIdx.x / 32;
    int laneId   = threadIdx.x % 32;
    long long n  = (long long)blockIdx.x * WARPS_PER_BLOCK_QMM + warpId;
    if (n >= N) return;

    const uint8_t* wRow = wBytes + n * numBlocks * bytesPerBlock;

    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;
        for (long long b = 0; b < numBlocks; ++b) {
            kernelspec::ggml::ScalarAccess access{wRow + b * bytesPerBlock};
            const AccT weight =
                static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, laneId)));
            const AccT prod = static_cast<AccT>(aRow[b * 32 + laneId]) * weight;
            for (int l = 0; l < 32; ++l) {
                const AccT laneProd = __shfl_sync(0xffffffffu, prod, l);
                if (laneId == 0) acc += laneProd;
            }
        }

        if (laneId == 0) {
            out[m * N + n] = static_cast<OutT>(acc);
        }
    }
}

template <typename ActT, typename OutT>
SD_KERNEL static void ggmlQMatMulBlockKernel(
    const ActT*    __restrict__ act,
    const uint8_t* __restrict__ wBytes,
    OutT*          __restrict__ out,
    long long M,
    long long N,
    long long K,
    long long numBlocks,   // K / elementsPerBlock
    int format,
    int bytesPerBlock,
    int elementsPerBlock)
{
    long long n = (long long)blockIdx.x;
    if (n >= N) return;

    using AccT = kernelspec::DoubleOrFloat32AccT<ActT, OutT>;

    const uint8_t* wRow = wBytes + n * numBlocks * bytesPerBlock;
    int tid      = threadIdx.x;
    int nThreads = blockDim.x;
    __shared__ AccT blockProd[256];

    // The trip count depends on blockIdx.y alone, so every thread of the block reaches each barrier.
    for (long long m = (long long)blockIdx.y; m < M; m += gridDim.y) {
        const ActT* aRow = act + m * K;

        AccT acc = 0;
        for (long long b = 0; b < numBlocks; ++b) {
            kernelspec::ggml::ScalarAccess access{wRow + b * bytesPerBlock};
            long long kBase = b * elementsPerBlock;
            for (int chunkBase = 0; chunkBase < elementsPerBlock; chunkBase += 256) {
                const int chunkLen = (elementsPerBlock - chunkBase) < 256 ? (elementsPerBlock - chunkBase) : 256;
                for (int e = tid; e < chunkLen; e += nThreads) {
                    const int elem = chunkBase + e;
                    const AccT wVal = static_cast<AccT>(static_cast<float>(kernelspec::ggml::decode(access, format, elem)));
                    blockProd[e] = static_cast<AccT>(aRow[kBase + elem]) * wVal;
                }
                __syncthreads();
                if (tid == 0) {
                    for (int e = 0; e < chunkLen; ++e) {
                        acc += blockProd[e];
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            out[m * N + n] = static_cast<OutT>(acc);
        }
    }
}

// ─── template dispatch launcher ──────────────────────────────────────────────
// ActT: activation storage, OutT: output storage (both dispatched over SD_FLOAT_TYPES). dims: x = the device's grid-y
// limit (cudaDevAttrMaxGridDimY, which caps the row stride), y = BLOCK and z = SHARED of the "ggml_qmatmul" key.
template <typename ActT, typename OutT>
static void launchQMatMul(NDArray* activations, const uint8_t* wBytes, NDArray* output,
                           long long M, long long N, long long K,
                           int quantType, const dim3& dims, cudaStream_t stream) {
    if (M == 0 || N == 0) return;  // no output element: nothing to launch
    // The M activation rows ride gridDim.y, whose limit is far below a legal M: grid.y = min(M, that limit), and every
    // kernel strides over m by gridDim.y. M is never clamped or rejected.
    const unsigned int rowBlocks =
        static_cast<unsigned int>(M < static_cast<long long>(dims.x) ? M : static_cast<long long>(dims.x));
    const ActT* act = reinterpret_cast<const ActT*>(activations->specialBuffer());
    OutT* out = reinterpret_cast<OutT*>(output->specialBuffer());
    if (quantType == 4) {  // Q8_0
        long long numBlocks = K / 32;
        // Grid: (ceil(N/WARPS_PER_BLOCK), rowBlocks)   Block: (32 * WARPS_PER_BLOCK); the kernel strides over m.
        dim3 grid((int)((N + WARPS_PER_BLOCK_QMM - 1) / WARPS_PER_BLOCK_QMM), rowBlocks);
        dim3 block(32 * WARPS_PER_BLOCK_QMM);
        ggmlQMatMulQ8_0Kernel<ActT, OutT><<<grid, block, 0, stream>>>(
            act, wBytes, out, M, N, K, numBlocks);
    } else if (quantType == 8) {  // Q4_K
        long long numBlocks = K / 256;
        // One block per (n, row stride), dims.y threads (a whole number of warps, <= 1024: the block reduction's
        // contract); the kernel strides over m.
        dim3 grid((int)N, rowBlocks);
        dim3 block(dims.y);
        ggmlQMatMulQ4KKernel<ActT, OutT><<<grid, block, dims.z, stream>>>(
            act, wBytes, out, M, N, K, numBlocks);
    } else if (quantType == 10) {  // Q6_K
        long long numBlocks = K / 256;
        dim3 grid((int)N, rowBlocks);
        dim3 block(dims.y);
        ggmlQMatMulQ6KKernel<ActT, OutT><<<grid, block, dims.z, stream>>>(
            act, wBytes, out, M, N, K, numBlocks);
    } else {
        // Every other GGML block format, through the generic kernel of its block length. The entry point has already
        // REQUIREd a format the geometry table names (ggmlQMatMulBytesPerBlock), so both counts are positive here.
        const int bytesPerBlock = ggmlQMatMulBytesPerBlock(quantType);
        const int elementsPerBlock = ggmlQMatMulElemsPerBlock(quantType);
        const long long numBlocks = K / elementsPerBlock;
        if (elementsPerBlock == 32) {
            dim3 grid((int)((N + WARPS_PER_BLOCK_QMM - 1) / WARPS_PER_BLOCK_QMM), rowBlocks);
            dim3 block(32 * WARPS_PER_BLOCK_QMM);
            ggmlQMatMulWarpKernel<ActT, OutT><<<grid, block, 0, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock);
        } else {
            dim3 grid((int)N, rowBlocks);
            dim3 block(dims.y);
            ggmlQMatMulBlockKernel<ActT, OutT><<<grid, block, dims.z, stream>>>(
                act, wBytes, out, M, N, K, numBlocks, quantType, bytesPerBlock, elementsPerBlock);
        }
    }
}

// An operand's logical C-order stream as one dense buffer: the array itself when its layout is dense in C order
// (VendorTensorLayout::isDenseC; a size-1 axis may carry any stride), otherwise a fresh C-order copy (NDArray::dup('c')
// assigns at the same logical coordinates, on the array's stream). The caller retires a copy with
// MmulHelper::deleteTemporary.
static NDArray* qmatmulDenseOperand(NDArray* arr) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(arr->shapeInfo()).isDenseC() ? arr : arr->dup('c');
}

// Where the products are written: the output itself when it is dense in C order, otherwise a fresh dense C-order array
// of its shape and dtype that the caller assigns into the output (NDArray::assign honours the output's strides).
static NDArray* qmatmulDenseTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

// ─── public entry point ───────────────────────────────────────────────────────
void ggmlQMatMul(sd::LaunchContext* context,
                 sd::NDArray* activations,
                 sd::NDArray* packedWeights,
                 sd::NDArray* output,
                 int quantType,
                 sd::LongType N,
                 sd::LongType K) {

    if (ggmlQMatMulBytesPerBlock(quantType) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: unsupported quantType");
    }
    if (ggmlOutputDtypeCode(activations->dataType()) < 0 || ggmlOutputDtypeCode(output->dataType()) < 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: activations and output must be FLOAT32/HALF/BFLOAT16/DOUBLE");
    }

    // Launch geometry for every 256-element format (the Q4_K / Q6_K kernels and the generic block kernel): registry key
    // "ggml_qmatmul" (GRID is structural, not configurable: the grids follow N and M; BLOCK = threads per block; SHARED =
    // unused dynamic bytes). The 32-element launches (Q8_0 and the generic warp kernel) do not read the key (their
    // kernels map warps to n through the compile-time WARPS_PER_BLOCK_QMM). The override is validated before the first
    // prepareSpecialUse so a bad value cannot leave an open bracket: the block reduction (blockReduceSum over
    // warpBuf[32]) uses full-warp shuffles, so BLOCK % 32 == 0 (BLOCK <= 1024 is part of the shared validator).
    const dim3 keyDims = getGridStrideLaunchDims("ggml_qmatmul", 1);
    if (ggmlQMatMulElemsPerBlock(quantType) != 32 && keyDims.y % 32 != 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: BLOCK_SIZE_GGML_QMATMUL must be a multiple of 32");
    }
    // The cap of the row stride: the device's own grid-y limit (65535 on every CUDA architecture), queried rather than
    // hardcoded, before the bracket opens so a failure cannot leave it open. It travels as dims.x, which the key's
    // structural GRID never fills (launchQMatMul).
    int maxGridY = 0;
    if (cudaDeviceGetAttribute(&maxGridY, cudaDevAttrMaxGridDimY, context->getDeviceID()) != cudaSuccess ||
        maxGridY <= 0) {
        THROW_EXCEPTION("ggml_qmatmul CUDA: cannot read the device's grid-y limit");
    }
    const dim3 dims(static_cast<unsigned int>(maxGridY), keyDims.y, keyDims.z);

    auto stream = context->getCudaStream();
    const bool capturing = DebugHelper::streamIsBeingCaptured(stream);
    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("ggml_qmatmul CUDA inherited error before preparation");
    }
    // The kernels read the activations as act[m * K + k] and the packed weights from their first byte, and write
    // out[m * N + n]: dense C-order buffers. Each operand is taken as its LOGICAL C-order stream whatever its layout (a
    // stepped, offset or permuted view, an F-order array) -- itself when dense, else its dense C-order copy -- and a
    // result that cannot be written directly is computed densely and assigned into the output.
    NDArray* act = qmatmulDenseOperand(activations);
    NDArray* weights = qmatmulDenseOperand(packedWeights);
    NDArray* result = qmatmulDenseTarget(output);
    NDArray::prepareSpecialUse({result}, {act, weights});
    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("ggml_qmatmul CUDA buffer preparation failed");
    }

    // Collapse leading dims into M
    sd::LongType M = 1;
    for (int i = 0; i < act->rankOf() - 1; ++i) M *= act->sizeAt(i);

    const uint8_t* wDev = reinterpret_cast<const uint8_t*>(weights->specialBuffer());

    BUILD_DOUBLE_SELECTOR(act->dataType(), result->dataType(), launchQMatMul,
                          (act, wDev, result, M, N, K, quantType, dims, *stream), SD_FLOAT_TYPES, SD_FLOAT_TYPES);

    // Do not publish successful output actuality after a failed launch. In
    // composite replay the next gap op would otherwise report this sticky error.
    if (!capturing) {
        const auto launchError = cudaGetLastError();
        if (launchError != cudaSuccess) {
            int device = -1;
            cudaGetDevice(&device);
            unsigned int streamFlags = 0;
            const auto streamStatus = cudaStreamGetFlags(*stream, &streamFlags);
            std::string detail = "ggml_qmatmul CUDA launch failed: device=" + std::to_string(device) +
                " contextDevice=" + std::to_string(context->getDeviceID()) +
                " stream=" + std::to_string(reinterpret_cast<uintptr_t>(*stream)) +
                " streamStatus=" + cudaGetErrorString(streamStatus) +
                " error=" + cudaGetErrorString(launchError);
            THROW_EXCEPTION(detail.c_str());
        }
    }
    NDArray::registerSpecialUse({result}, {act, weights});
    if (result != output) {
        output->assign(result);
        MmulHelper::deleteTemporary(result);
    }
    if (act != activations) MmulHelper::deleteTemporary(act);
    if (weights != packedWeights) MmulHelper::deleteTemporary(weights);
}

// ggmlQMatMulBytesPerBlock and ggmlQMatMulElemsPerBlock are declared as
// static SD_INLINE in ggml_qmatmul.h — each TU gets its own inline copy.
// No redefinition needed here.

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // NOT_EXCLUDED(OP_ggml_qmatmul)
