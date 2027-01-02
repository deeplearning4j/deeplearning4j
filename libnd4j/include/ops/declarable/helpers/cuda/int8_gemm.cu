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
// INT8 scaled GEMM — CUDA implementation.
// Uses cublasGemmEx with CUBLAS_COMPUTE_32I on the persistent cuBLAS handle (capture-safe,
// persistent thread-local INT32 scratch) when aligned (N%4==0 && K%4==0) and BLAS is enabled,
// with a shared-memory-staged INT8->INT32 fused fallback for unaligned shapes or blasDelegationOff.
//

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <array/DataTypeUtils.h>
#include <array/NDArray.h>
#include <execution/cuda/LaunchDims.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <helpers/BlasDelegation.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <helpers/MmulHelper.h>
#include <ops/declarable/helpers/int8_gemm.h>
#include <system/Environment.h>
#include <system/env_functions.h>
#include <system/type_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <climits>
#include <vector>

extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////////
// Dequantize + apply bias kernel
// output_fp = int32_accum * scaleA * scaleB + bias
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename OutT>
SD_KERNEL void dequantizeInt32Kernel(
    const int32_t* __restrict__ accumulator,  // [M, N] INT32 GEMM output
    const AccT* __restrict__ scaleA,          // [M] or [1] per-token or per-tensor
    const AccT* __restrict__ scaleB,          // [N] or [1] per-channel or per-tensor
    const AccT* __restrict__ bias,            // [N] or nullptr
    OutT* __restrict__ output,                // [M, N]
    const LongType M,
    const LongType N,
    const bool perTokenA,                     // true if scaleA is [M], false if [1]
    const bool perChannelB) {                 // true if scaleB is [N], false if [1]

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    const LongType row = idx / N;
    const LongType col = idx % N;

    const AccT sA = perTokenA ? scaleA[row] : scaleA[0];
    const AccT sB = perChannelB ? scaleB[col] : scaleB[0];

    AccT val = static_cast<AccT>(accumulator[idx]) * sA * sB;

    if (bias != nullptr) {
        val += bias[col];
    }

    output[idx] = static_cast<OutT>(val);
}

//////////////////////////////////////////////////////////////////////////////
// Fused INT8->INT32 dot + dequantize fallback kernel (handles unaligned N/K,
// blasDelegationOff, or capture without pre-allocated scratch; zero scratch needed).
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename OutT>
SD_KERNEL void int8ScaledGemmDirectKernel(
    const int8_t* __restrict__ A,             // [M, K]
    const int8_t* __restrict__ B,             // [K, N]
    const AccT* __restrict__ scaleA,          // [M] or [1]
    const AccT* __restrict__ scaleB,          // [N] or [1]
    const AccT* __restrict__ bias,            // [N] or nullptr
    OutT* __restrict__ output,                // [M, N]
    const LongType M,
    const LongType K,
    const LongType N,
    const bool perTokenA,
    const bool perChannelB) {

    constexpr int kTileK = 256;
    __shared__ int32_t sA[kTileK];

    const LongType col = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;

    for (LongType row = static_cast<LongType>(blockIdx.y); row < M; row += gridDim.y) {
        const int8_t* aRow = A + row * K;
        int32_t acc = 0;

        for (LongType k0 = 0; k0 < K; k0 += kTileK) {
            const int tileLen = static_cast<int>((K - k0) < kTileK ? (K - k0) : kTileK);
            for (int kk = threadIdx.x; kk < tileLen; kk += blockDim.x) {
                sA[kk] = static_cast<int32_t>(aRow[k0 + kk]);
            }
            __syncthreads();
            if (col < N) {
                for (int kk = 0; kk < tileLen; ++kk) {
                    acc += sA[kk] * static_cast<int32_t>(B[(k0 + kk) * N + col]);
                }
            }
            __syncthreads();
        }

        if (col < N) {
            const AccT sa = perTokenA ? scaleA[row] : scaleA[0];
            const AccT sb = perChannelB ? scaleB[col] : scaleB[0];
            AccT val = static_cast<AccT>(acc) * sa * sb;
            if (bias != nullptr) {
                val += bias[col];
            }
            output[row * N + col] = static_cast<OutT>(val);
        }
    }
}

struct Int8AccumScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
};

static int32_t* ensureInt8AccumScratch(int device, size_t neededBytes, cudaStream_t* stream, bool capturing) {
    static thread_local Int8AccumScratchSlot tl_scratch[16] = {};
    if (device < 0 || device >= 16 || neededBytes == 0) return nullptr;
    if (tl_scratch[device].ptr != nullptr && tl_scratch[device].bytes >= neededBytes) {
        sd::cuda::retainCapturedDeviceScratch(tl_scratch[device].ptr, capturing);
        return reinterpret_cast<int32_t*>(tl_scratch[device].ptr);
    }
    if (capturing) return nullptr;
    if (tl_scratch[device].ptr != nullptr) {
        sd::cuda::retireCapturedDeviceScratch(tl_scratch[device].ptr, stream);
        tl_scratch[device].ptr = nullptr;
        tl_scratch[device].bytes = 0;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, neededBytes) != cudaSuccess || p == nullptr) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureInt8AccumScratch");
        return nullptr;
    }
    tl_scratch[device].ptr = p;
    tl_scratch[device].bytes = neededBytes;
    return reinterpret_cast<int32_t*>(p);
}

static NDArray* int8DenseOperand(NDArray* arr) {
    return kernelspec::VendorTensorLayout::fromShapeInfo(arr->shapeInfo()).isDenseC() ? arr : arr->dup('c');
}

static NDArray* int8DenseTarget(NDArray* output) {
    if (kernelspec::VendorTensorLayout::fromShapeInfo(output->shapeInfo()).isDenseC()) return output;
    std::vector<LongType> shape(output->shapeOf(), output->shapeOf() + output->rankOf());
    return new NDArray('c', shape, output->dataType(), output->getContext());
}

static NDArray* int8DenseAsType(NDArray* arr, DataType targetType) {
    if (arr == nullptr) return nullptr;
    if (arr->dataType() == targetType) {
        return int8DenseOperand(arr);
    }
    NDArray* casted = arr->cast(targetType);
    if (kernelspec::VendorTensorLayout::fromShapeInfo(casted->shapeInfo()).isDenseC()) {
        return casted;
    }
    NDArray* dense = casted->dup('c');
    MmulHelper::deleteTemporary(casted);
    return dense;
}

//////////////////////////////////////////////////////////////////////////////
// C_int32 = A_int8 * B_int8 via cublasGemmEx (when aligned & BLAS allowed),
// then dequantize to output type; or fused INT8->OutT kernel fallback.
//////////////////////////////////////////////////////////////////////////////
template <typename AccT, typename OutT>
static void int8ScaledGemm_(LaunchContext* context,
                            NDArray* A,
                            NDArray* B,
                            NDArray* scaleA,
                            NDArray* scaleB,
                            NDArray* output,
                            NDArray* bias) {
    const LongType M = A->sizeAt(0);
    const LongType K = A->sizeAt(1);
    const LongType N = B->sizeAt(1);

    // Validate launch geometry and device grid-y limit before opening any special-use bracket.
    const dim3 dequantDims = getGridStrideLaunchDims("int8_gemm_dequantize", M * N);
    int maxGridY = 0;
    if (cudaDeviceGetAttribute(&maxGridY, cudaDevAttrMaxGridDimY, context->getDeviceID()) != cudaSuccess ||
        maxGridY <= 0) {
        THROW_EXCEPTION("int8ScaledGemm CUDA: cannot read the device's grid-y limit");
    }

    if (M <= 0 || N <= 0) return;

    auto stream = context->getCudaStream();
    const bool capturing = DebugHelper::streamIsBeingCaptured(stream);

    NDArray* aDense = int8DenseOperand(A);
    NDArray* bDense = int8DenseOperand(B);
    NDArray* outDense = int8DenseTarget(output);

    const DataType accType = DataTypeUtils::fromT<AccT>();
    NDArray* accScaleA = int8DenseAsType(scaleA, accType);
    NDArray* accScaleB = int8DenseAsType(scaleB, accType);
    NDArray* accBias = int8DenseAsType(bias, accType);

    NDArray::prepareSpecialUse({outDense}, {aDense, bDense, accScaleA, accScaleB});
    if (accBias != nullptr) NDArray::prepareSpecialUse({}, {accBias});

    const bool perTokenA = (scaleA->lengthOf() > 1);
    const bool perChannelB = (scaleB->lengthOf() > 1);
    const AccT* biasPtr = (accBias != nullptr) ? reinterpret_cast<const AccT*>(accBias->specialBuffer()) : nullptr;

    // Fast path: cublasGemmEx INT8xINT8->INT32 on the persistent cuBLAS handle.
    // Row-major C[M,N] = A[M,K] * B[K,N]  <=>  Col-major C_cm[N,M] = B_cm[N,K] * A_cm[K,M] (OP_N, OP_N).
    // CUDA_R_8I cublasGemmEx requires lda % 4 == 0 && ldb % 4 == 0 && ldc % 4 == 0 (i.e. N%4==0 && K%4==0).
    bool usedCublas = false;
    const bool blasAllowed =
        !sd::blasDelegationOff() && sd::Environment::getInstance().isEnableBlas() && sd::env_helpersAllowed();
    if (blasAllowed && K > 0 && (N % 4 == 0) && (K % 4 == 0) &&
        M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
        const size_t accumBytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(int32_t);
        int32_t* accumBuf = ensureInt8AccumScratch(context->getDeviceID(), accumBytes, stream, capturing);
        if (accumBuf != nullptr) {
            cublasHandle_t handle = *reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
            if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() &&
                DebugHelper::currentCaptureStream() == nullptr) {
                const cublasStatus_t streamStatus = cublasSetStream(handle, *stream);
                if (streamStatus != CUBLAS_STATUS_SUCCESS) {
                    std::string msg = "int8ScaledGemm CUDA failed [cublasSetStream]; Error code: [" +
                                      std::to_string(streamStatus) + "]";
                    THROW_EXCEPTION(msg.c_str());
                }
            }
            const int32_t alpha = 1;
            const int32_t beta = 0;
            const cublasGemmAlgo_t gemmAlgo = tl_cublasLtDisabled
                ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
            const cublasStatus_t status = cublasGemmEx(
                handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                bDense->specialBuffer(), CUDA_R_8I, static_cast<int>(N),
                aDense->specialBuffer(), CUDA_R_8I, static_cast<int>(K),
                &beta,
                accumBuf, CUDA_R_32I, static_cast<int>(N),
                CUBLAS_COMPUTE_32I,
                gemmAlgo);
            if (status == CUBLAS_STATUS_SUCCESS) {
                const int threads = static_cast<int>(dequantDims.y);
                const int blocks = static_cast<int>((M * N + threads - 1) / threads);
                dequantizeInt32Kernel<AccT, OutT><<<blocks, threads, dequantDims.z, *stream>>>(
                    accumBuf,
                    reinterpret_cast<const AccT*>(accScaleA->specialBuffer()),
                    reinterpret_cast<const AccT*>(accScaleB->specialBuffer()),
                    biasPtr,
                    reinterpret_cast<OutT*>(outDense->specialBuffer()),
                    M, N, perTokenA, perChannelB);
                usedCublas = true;
            }
        }
    }

    if (!usedCublas) {
        const unsigned int blockSize = dequantDims.y;
        const unsigned int colBlocks = static_cast<unsigned int>((N + blockSize - 1) / blockSize);
        const unsigned int rowBlocks =
            static_cast<unsigned int>(M < static_cast<LongType>(maxGridY) ? M : maxGridY);
        dim3 grid(colBlocks, rowBlocks);
        int8ScaledGemmDirectKernel<AccT, OutT><<<grid, blockSize, dequantDims.z, *stream>>>(
            reinterpret_cast<const int8_t*>(aDense->specialBuffer()),
            reinterpret_cast<const int8_t*>(bDense->specialBuffer()),
            reinterpret_cast<const AccT*>(accScaleA->specialBuffer()),
            reinterpret_cast<const AccT*>(accScaleB->specialBuffer()),
            biasPtr,
            reinterpret_cast<OutT*>(outDense->specialBuffer()),
            M, K, N, perTokenA, perChannelB);
    }

    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("int8ScaledGemm failed");
    }

    NDArray::registerSpecialUse({outDense}, {aDense, bDense, accScaleA, accScaleB});
    if (accBias != nullptr) NDArray::registerSpecialUse({}, {accBias});

    if (outDense != output) {
        output->assign(outDense);
        MmulHelper::deleteTemporary(outDense);
    }
    if (aDense != A) MmulHelper::deleteTemporary(aDense);
    if (bDense != B) MmulHelper::deleteTemporary(bDense);
    if (accScaleA != scaleA) MmulHelper::deleteTemporary(accScaleA);
    if (accScaleB != scaleB) MmulHelper::deleteTemporary(accScaleB);
    if (accBias != bias && accBias != nullptr) MmulHelper::deleteTemporary(accBias);
}

//////////////////////////////////////////////////////////////////////////////
// Public: int8ScaledGemm
//////////////////////////////////////////////////////////////////////////////
void int8ScaledGemm(LaunchContext* context,
                     NDArray* A,
                     NDArray* B,
                     NDArray* scaleA,
                     NDArray* scaleB,
                     NDArray* output,
                     NDArray* bias) {
    if (A->dataType() != DataType::INT8 || B->dataType() != DataType::INT8) {
        THROW_EXCEPTION("int8ScaledGemm: A and B must be INT8");
    }

    const DataType accumulator = kernelspec::doubleOrFloat32Accumulator(
        {scaleA->dataType(), scaleB->dataType(), bias != nullptr ? bias->dataType() : output->dataType(),
         output->dataType()});
    BUILD_DOUBLE_SELECTOR(accumulator, output->dataType(), int8ScaledGemm_,
                          (context, A, B, scaleA, scaleB, output, bias), SD_NATIVE_FLOAT_TYPES, SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
