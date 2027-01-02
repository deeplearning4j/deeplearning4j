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
// Weight dequantization CUDA kernels for AWQ, GPTQ, and Marlin formats.
// Enables low-bit weight-only quantized model inference.
//

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <array/DataTypeUtils.h>
#include <helpers/BlasDelegation.h>
#include <helpers/DebugHelper.h>
#include <graph/gpu/CapturedDeviceScratch.h>
#include <helpers/MmulHelper.h>
#include <array/NDArray.h>
#include <array/NDArrayFactory.h>
#include <types/float16.h>
#include <execution/cuda/LaunchDims.h>
#include <ops/declarable/helpers/weight_dequant.h>
#include <ops/op_types.h>

extern SD_TLS_EXPORT thread_local bool tl_cublasGapStreamReady;

namespace sd {
namespace ops {
namespace helpers {

struct MarlinDequantScratchSlot {
    void* ptr = nullptr;
    size_t bytes = 0;
};

static void* ensureMarlinDequantScratch(int device, size_t neededBytes, cudaStream_t* stream, bool capturing) {
    static thread_local MarlinDequantScratchSlot tl_scratch[16] = {};
    if (device < 0 || device >= 16 || neededBytes == 0) return nullptr;
    if (tl_scratch[device].ptr != nullptr && tl_scratch[device].bytes >= neededBytes) {
        sd::cuda::retainCapturedDeviceScratch(tl_scratch[device].ptr, capturing);
        return tl_scratch[device].ptr;
    }
    if (capturing) return nullptr;
    if (tl_scratch[device].ptr != nullptr) {
        sd::cuda::retireCapturedDeviceScratch(tl_scratch[device].ptr, stream);
        tl_scratch[device].ptr = nullptr;
        tl_scratch[device].bytes = 0;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, neededBytes) != cudaSuccess || p == nullptr) {
        DebugHelper::clearExpectedCudaErrorNoexcept(cudaSuccess, "ensureMarlinDequantScratch");
        return nullptr;
    }
    tl_scratch[device].ptr = p;
    tl_scratch[device].bytes = neededBytes;
    return p;
}

//////////////////////////////////////////////////////////////////////////////
// AWQ group dequantization kernel
// One output element per thread over a grid-stride loop. Every operand is
// addressed through its own strides, so transposed or sliced views need no
// copy; values are computed in the aggregate type of the output.
//////////////////////////////////////////////////////////////////////////////
template <typename S, typename Z>
SD_KERNEL static void awqDequantizeKernel(const uint8_t* packedWeights, const LongType* packedShapeInfo,
                                          const S* scales, const LongType* scalesShapeInfo, const S* zeros,
                                          const LongType* zerosShapeInfo, Z* output, const LongType* outputShapeInfo,
                                          int groupSize, int numBits) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  const LongType inFeatures = shape::shapeOf(outputShapeInfo)[1];
  const LongType length = shape::length(outputShapeInfo);
  const LongType* packedStrides = shape::stride(packedShapeInfo);
  const LongType* scaleStrides = shape::stride(scalesShapeInfo);
  const LongType* zeroStrides = zeros != nullptr ? shape::stride(zerosShapeInfo) : nullptr;
  const LongType* outStrides = shape::stride(outputShapeInfo);
  const int codesPerByte = 8 / numBits;
  const AccT midpoint = static_cast<AccT>(1 << (numBits - 1));
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType n = linear / inFeatures;
    const LongType k = linear % inFeatures;
    const LongType group = k / groupSize;
    const uint8_t byte = packedWeights[n * packedStrides[0] + (k / codesPerByte) * packedStrides[1]];
    const AccT code = static_cast<AccT>(awqCode(byte, static_cast<int>(k % codesPerByte), numBits));
    const AccT scale = static_cast<AccT>(scales[n * scaleStrides[0] + group * scaleStrides[1]]);
    const AccT zero =
        zeros != nullptr ? static_cast<AccT>(zeros[n * zeroStrides[0] + group * zeroStrides[1]]) : midpoint;
    output[n * outStrides[0] + k * outStrides[1]] = static_cast<Z>((code - zero) * scale);
  }
}

template <typename S, typename Z>
static void awqDequantizeLauncher_(LaunchContext* context, NDArray* packedWeights, NDArray* scales, NDArray* zeros,
                                   NDArray* output, int groupSize, int numBits) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("awq_dequantize");
  const LongType needed = (output->lengthOf() - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  awqDequantizeKernel<S, Z><<<blocks, dims.y, dims.z, *stream>>>(
      static_cast<const uint8_t*>(packedWeights->specialBuffer()), packedWeights->specialShapeInfo(),
      static_cast<const S*>(scales->specialBuffer()), scales->specialShapeInfo(),
      zeros != nullptr ? static_cast<const S*>(zeros->specialBuffer()) : nullptr,
      zeros != nullptr ? zeros->specialShapeInfo() : nullptr, static_cast<Z*>(output->specialBuffer()),
      output->specialShapeInfo(), groupSize, numBits);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("awqDequantize launch failed");
  }
}

//////////////////////////////////////////////////////////////////////////////
// AWQ group dequantization kernel for AutoAWQ GEMM words
// The packed weights are 4-byte words [inFeatures, outFeatures / 8]: word (k, c) holds the 4-bit codes of the output
// channels n = 8 * c .. 8 * c + 7 for input feature k, channel n in nibble awqWordNibble(n % 8). The zero points are the
// scales' type [outFeatures, numGroups] (`zeros`), or words [numGroups, outFeatures / 8] in the same layout
// (`zeroWords`), or absent (the middle of the 4-bit code range, 8); at most one of the two pointers is set. One output
// element per thread over a grid-stride loop, every operand addressed through its own strides.
//////////////////////////////////////////////////////////////////////////////
template <typename S, typename Z>
SD_KERNEL static void awqDequantizeWordsKernel(const uint32_t* packedWeights, const LongType* packedShapeInfo,
                                               const S* scales, const LongType* scalesShapeInfo, const S* zeros,
                                               const uint32_t* zeroWords, const LongType* zerosShapeInfo, Z* output,
                                               const LongType* outputShapeInfo, int groupSize) {
  using AccT = typename simdOps::AggregateType<Z>::type;
  const LongType inFeatures = shape::shapeOf(outputShapeInfo)[1];
  const LongType length = shape::length(outputShapeInfo);
  const LongType* packedStrides = shape::stride(packedShapeInfo);
  const LongType* scaleStrides = shape::stride(scalesShapeInfo);
  const LongType* zeroStrides = (zeros != nullptr || zeroWords != nullptr) ? shape::stride(zerosShapeInfo) : nullptr;
  const LongType* outStrides = shape::stride(outputShapeInfo);
  const AccT midpoint = static_cast<AccT>(8);
  for (LongType linear = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x; linear < length;
       linear += static_cast<LongType>(gridDim.x) * blockDim.x) {
    const LongType n = linear / inFeatures;
    const LongType k = linear % inFeatures;
    const LongType group = k / groupSize;
    const int channel = static_cast<int>(n % 8);
    const LongType wordColumn = n / 8;
    const AccT code =
        static_cast<AccT>(awqWordCode(packedWeights[k * packedStrides[0] + wordColumn * packedStrides[1]], channel));
    const AccT scale = static_cast<AccT>(scales[n * scaleStrides[0] + group * scaleStrides[1]]);
    AccT zero = midpoint;
    if (zeroWords != nullptr) {
      zero = static_cast<AccT>(awqWordCode(zeroWords[group * zeroStrides[0] + wordColumn * zeroStrides[1]], channel));
    } else if (zeros != nullptr) {
      zero = static_cast<AccT>(zeros[n * zeroStrides[0] + group * zeroStrides[1]]);
    }
    output[n * outStrides[0] + k * outStrides[1]] = static_cast<Z>((code - zero) * scale);
  }
}

template <typename S, typename Z>
static void awqDequantizeWordsLauncher_(LaunchContext* context, NDArray* packedWeights, NDArray* scales,
                                        NDArray* zeros, NDArray* output, int groupSize) {
  auto* stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("awq_dequantize");
  const LongType needed = (output->lengthOf() - 1) / dims.y + 1;
  const unsigned int blocks = needed < dims.x ? static_cast<unsigned int>(needed) : dims.x;
  const bool zeroWords = zeros != nullptr && awqIsWordPacked(zeros);
  awqDequantizeWordsKernel<S, Z><<<blocks, dims.y, dims.z, *stream>>>(
      static_cast<const uint32_t*>(packedWeights->specialBuffer()), packedWeights->specialShapeInfo(),
      static_cast<const S*>(scales->specialBuffer()), scales->specialShapeInfo(),
      zeros != nullptr && !zeroWords ? static_cast<const S*>(zeros->specialBuffer()) : nullptr,
      zeroWords ? static_cast<const uint32_t*>(zeros->specialBuffer()) : nullptr,
      zeros != nullptr ? zeros->specialShapeInfo() : nullptr, static_cast<Z*>(output->specialBuffer()),
      output->specialShapeInfo(), groupSize);
  if (!DebugHelper::streamIsBeingCaptured(stream)) {
    DebugHelper::checkGlobalErrorCode("awqDequantize launch failed");
  }
}

//////////////////////////////////////////////////////////////////////////////
// GPTQ INT4 dequantization kernel with optional permutation (g_idx)
// packed_weights: [outF, inF/2] packed INT4 pairs
// scales: [numGroups, outF]
// zeros: [numGroups, outF/8] packed zero-points (8 INT4 zeros per uint32)
// g_idx: [inF] maps input column to quantization group
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void gptqDequantizeKernel(
    const uint8_t* __restrict__ packedWeights,  // [outF, inF/2]
    const T* __restrict__ scales,               // [numGroups, outF]
    const uint32_t* __restrict__ zeros,         // [numGroups, outF/8] packed
    const int32_t* __restrict__ gIdx,           // [inF] or nullptr
    T* __restrict__ output,                     // [outF, inF]
    const LongType outFeatures,
    const LongType inFeatures,
    const int groupSize,
    const int bits) {

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType totalElements = outFeatures * inFeatures;
    if (idx >= totalElements) return;

    const LongType row = idx / inFeatures;
    const LongType col = idx % inFeatures;

    // Determine quantization group
    int group;
    if (gIdx != nullptr) {
        group = gIdx[col];
    } else {
        group = static_cast<int>(col / groupSize);
    }

    // Read packed byte and extract value
    const LongType packedIdx = row * (inFeatures / 2) + col / 2;
    uint8_t packed = packedWeights[packedIdx];

    int intVal;
    if (bits == 4) {
        if (col % 2 == 0) {
            intVal = packed & 0x0F;
        } else {
            intVal = (packed >> 4) & 0x0F;
        }
    } else {
        // INT8 mode
        intVal = static_cast<int>(reinterpret_cast<const int8_t*>(packedWeights)[row * inFeatures + col]);
    }

    // Read scale
    float scale = static_cast<float>(scales[group * outFeatures + row]);

    // Read zero-point from packed format
    float zero = 0.0f;
    if (zeros != nullptr && bits == 4) {
        LongType zeroWordIdx = group * (outFeatures / 8) + row / 8;
        int zeroShift = (static_cast<int>(row % 8)) * 4;
        uint32_t zeroWord = zeros[zeroWordIdx];
        zero = static_cast<float>((zeroWord >> zeroShift) & 0x0F);
    }

    float dequant = (static_cast<float>(intVal) - zero) * scale;
    output[idx] = static_cast<T>(dequant);
}

//////////////////////////////////////////////////////////////////////////////
// Marlin-style fused dequantize + GEMM kernel
// This is a simplified version that dequantizes then calls cuBLAS.
// A full Marlin kernel with fused dequant+TC math requires extensive
// assembly-level optimization; this provides the correct API and
// functional baseline.
//////////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void marlinDequantizeKernel(
    const uint8_t* __restrict__ marlinWeights,  // [K/16, N*16/8] packed
    const T* __restrict__ scales,               // [numGroups, N]
    T* __restrict__ dequantized,                // [K, N] output
    const LongType K,
    const LongType N,
    const int groupSize) {

    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType totalElements = K * N;
    if (idx >= totalElements) return;

    const LongType row = idx / N;  // K dimension
    const LongType col = idx % N;  // N dimension

    // Marlin packing: weights are stored in tiles of 16x16
    // with INT4 values packed 8 per uint32.
    // Simplified: treat as standard row-major INT4 packing for the baseline.
    const LongType packedIdx = (row * N + col) / 2;
    uint8_t packed = marlinWeights[packedIdx];

    int intVal;
    if (idx % 2 == 0) {
        intVal = packed & 0x0F;
    } else {
        intVal = (packed >> 4) & 0x0F;
    }

    // Apply scale
    int group = (groupSize > 0) ? static_cast<int>(row / groupSize) : 0;
    LongType numGroups = (groupSize > 0) ? (K + groupSize - 1) / groupSize : 1;
    float scale = static_cast<float>(scales[group * N + col]);

    // INT4 unsigned → signed: subtract 8
    float dequant = (static_cast<float>(intVal) - 8.0f) * scale;
    dequantized[idx] = static_cast<T>(dequant);
}

//////////////////////////////////////////////////////////////////////////////
// Public: awqDequantize
//////////////////////////////////////////////////////////////////////////////
void awqDequantize(LaunchContext* context, NDArray* packedWeights, NDArray* scales, NDArray* zeros, NDArray* output,
                   int groupSize, int numBits) {
  awqDequantizeCheck(packedWeights, scales, zeros, output, groupSize, numBits);
  if (output->isEmpty()) return;
  NDArray::prepareSpecialUse({output}, {packedWeights, scales, zeros});
  if (awqIsWordPacked(packedWeights)) {
    // 4-byte words: the AutoAWQ GEMM layout (the check above has fixed numBits at 4)
    BUILD_DOUBLE_SELECTOR(scales->dataType(), output->dataType(), awqDequantizeWordsLauncher_,
                          (context, packedWeights, scales, zeros, output, groupSize), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    BUILD_DOUBLE_SELECTOR(scales->dataType(), output->dataType(), awqDequantizeLauncher_,
                          (context, packedWeights, scales, zeros, output, groupSize, numBits), SD_FLOAT_TYPES,
                          SD_FLOAT_TYPES);
  }
  NDArray::registerSpecialUse({output}, {packedWeights, scales, zeros});
}

// Type-erased launchers: dispatched over the floating types with BUILD_SINGLE_SELECTOR.
template <typename T>
static void gptqDequantizeLauncher_(const void* packedWeights, const void* scales, const void* zeros, const void* gIdx,
                                    void* output, LongType outFeatures, LongType inFeatures, int groupSize, int bits,
                                    const dim3& dims, cudaStream_t stream) {
  const LongType totalElements = outFeatures * inFeatures;
  const int threads = static_cast<int>(dims.y);
  const int blocks = static_cast<int>((totalElements + threads - 1) / threads);
  gptqDequantizeKernel<T><<<blocks, threads, dims.z, stream>>>(
      static_cast<const uint8_t*>(packedWeights), static_cast<const T*>(scales), static_cast<const uint32_t*>(zeros),
      static_cast<const int32_t*>(gIdx), static_cast<T*>(output), outFeatures, inFeatures, groupSize, bits);
}

template <typename T>
static void marlinDequantizeLauncher_(const void* marlinWeights, const void* scales, void* dequantized, LongType K,
                                      LongType N, int groupSize, const dim3& dims, cudaStream_t stream) {
  const LongType totalElements = K * N;
  const int threads = static_cast<int>(dims.y);
  const int blocks = static_cast<int>((totalElements + threads - 1) / threads);
  marlinDequantizeKernel<T><<<blocks, threads, dims.z, stream>>>(
      static_cast<const uint8_t*>(marlinWeights), static_cast<const T*>(scales), static_cast<T*>(dequantized), K, N,
      groupSize);
}

//////////////////////////////////////////////////////////////////////////////
// Public: gptqDequantize
//////////////////////////////////////////////////////////////////////////////
void gptqDequantize(LaunchContext* context,
                     NDArray* packedWeights,
                     NDArray* scales,
                     NDArray* zeros,
                     NDArray* gIdx,
                     NDArray* output,
                     int groupSize,
                     int bits) {
    const LongType outFeatures = output->sizeAt(0);
    const LongType inFeatures = output->sizeAt(1);
    const LongType totalElements = outFeatures * inFeatures;

    // Everything that can throw runs before the bracket opens. Geometry: registry key "weight_dequant" (GRID unused: one
    // thread per element, no stride, grid = ceil(total / BLOCK); BLOCK = threads per block; SHARED = unused dynamic bytes).
    const auto dtype = output->dataType();
    if (!DataTypeUtils::isR(dtype)) {
        THROW_EXCEPTION("gptqDequantize: unsupported output data type (floating types only)");
    }
    const dim3 dims = getGridStrideLaunchDims("weight_dequant", totalElements);

    NDArray::prepareSpecialUse({output}, {packedWeights, scales});
    if (zeros != nullptr) NDArray::prepareSpecialUse({}, {zeros});
    if (gIdx != nullptr) NDArray::prepareSpecialUse({}, {gIdx});

    auto stream = context->getCudaStream();

    const void* zerosPtr = (zeros != nullptr) ? zeros->specialBuffer() : nullptr;
    const void* gIdxPtr = (gIdx != nullptr) ? gIdx->specialBuffer() : nullptr;

    BUILD_SINGLE_SELECTOR(dtype, gptqDequantizeLauncher_,
                          (packedWeights->specialBuffer(), scales->specialBuffer(), zerosPtr, gIdxPtr,
                           output->specialBuffer(), outFeatures, inFeatures, groupSize, bits, dims, *stream),
                          SD_FLOAT_TYPES);

    if (!DebugHelper::streamIsBeingCaptured(stream)) {
        DebugHelper::checkGlobalErrorCode("gptqDequantize failed");
    }
    NDArray::registerSpecialUse({output}, {packedWeights, scales});
    if (zeros != nullptr) NDArray::registerSpecialUse({}, {zeros});
    if (gIdx != nullptr) NDArray::registerSpecialUse({}, {gIdx});
}

//////////////////////////////////////////////////////////////////////////////
// Public: marlinGemm
// Functional baseline: dequantize + cuBLAS GEMM (HALF operands and result with an FP32 accumulator).
// Uses caller-supplied workspace or persistent thread-local per-device scratch to avoid per-call
// allocations and remain CUDA graph capture-safe.
//////////////////////////////////////////////////////////////////////////////
void marlinGemm(LaunchContext* context,
                 NDArray* input,
                 NDArray* marlinWeights,
                 NDArray* scales,
                 NDArray* output,
                 NDArray* workspace,
                 int groupSize) {
    const LongType M = input->sizeAt(0);
    const LongType K = input->sizeAt(1);
    const LongType N = output->sizeAt(1);

    // Everything that can throw runs before the first prepareSpecialUse and before any temporary exists.
    // The GEMM below is cublasGemmEx (HALF) / cublasSgemm (FLOAT32), so only HALF and FLOAT32 are supported.
    // Geometry: registry key "weight_dequant" (same as gptq).
    const auto dtype = input->dataType();
    if (dtype != DataType::FLOAT32 && dtype != DataType::HALF) {
        THROW_EXCEPTION("marlinGemm: unsupported data type (use FLOAT32 or HALF)");
    }
    const dim3 dequantDims = getGridStrideLaunchDims("weight_dequant", K * N);

    if (M <= 0 || N <= 0 || K <= 0) return;

    auto stream = context->getCudaStream();
    const bool capturing = DebugHelper::streamIsBeingCaptured(stream);

    NDArray::prepareSpecialUse({output}, {input, marlinWeights, scales});

    const size_t dequantBytes = static_cast<size_t>(K) * static_cast<size_t>(N) * DataTypeUtils::sizeOf(dtype);
    const bool delegationOff = sd::blasDelegationOff();

    // Reuse caller workspace or persistent per-device scratch on the fast cuBLAS path (zero alloc / capture-safe).
    void* dequantPtr = nullptr;
    bool usingWorkspace = false;
    NDArray* dequantized = nullptr;
    if (!delegationOff) {
        if (workspace != nullptr &&
            static_cast<size_t>(workspace->lengthOf()) * workspace->sizeOfT() >= dequantBytes) {
            NDArray::prepareSpecialUse({workspace}, {});
            dequantPtr = workspace->specialBuffer();
            usingWorkspace = true;
        } else {
            dequantPtr = ensureMarlinDequantScratch(context->getDeviceID(), dequantBytes, stream, capturing);
        }
    }
    if (dequantPtr == nullptr) {
        std::vector<sd::LongType> dequantShape = {K, N};
        dequantized = NDArrayFactory::create_('c', dequantShape, dtype, context);
        NDArray::prepareSpecialUse({dequantized}, {marlinWeights, scales});
        dequantPtr = dequantized->specialBuffer();
    }

    BUILD_SINGLE_SELECTOR(dtype, marlinDequantizeLauncher_,
                          (marlinWeights->specialBuffer(), scales->specialBuffer(), dequantPtr, K, N,
                           groupSize, dequantDims, *stream),
                          SD_FLOAT_TYPES);

    if (dequantized != nullptr) {
        NDArray::registerSpecialUse({dequantized}, {marlinWeights, scales});
        NDArray::prepareSpecialUse({output}, {input, dequantized});
    }

    cublasStatus_t gemmStatus = CUBLAS_STATUS_SUCCESS;
    if (delegationOff) {
        // cuBLAS is a vendor GEMM, off under SD_BLAS_FALLBACK or a BlasHelper::ThreadDelegationOff exactly as host
        // BLAS is: MmulHelper's own zero-seeded serial fold computes Z = X . W instead (it, too, keeps cuBLAS off).
        MmulHelper::mmul(input, dequantized, output, 1.0, 0.0, 'c');
    } else {
        cublasHandle_t handle = *reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
        if (!tl_cublasGapStreamReady && !DebugHelper::inCaptureRegion() &&
            DebugHelper::currentCaptureStream() == nullptr) {
            const cublasStatus_t streamStatus = cublasSetStream(handle, *stream);
            if (streamStatus != CUBLAS_STATUS_SUCCESS) {
                if (dequantized != nullptr) {
                    NDArray::registerSpecialUse({output}, {input, dequantized});
                    MmulHelper::deleteTemporary(dequantized);
                }
                if (usingWorkspace) NDArray::registerSpecialUse({workspace}, {});
                NDArray::registerSpecialUse({output}, {input, marlinWeights, scales});
                std::string msg = "marlinGemm cuda failed [cublasSetStream]; Error code: [" +
                                  std::to_string(streamStatus) + "]";
                THROW_EXCEPTION(msg.c_str());
            }
        }

        // Row-major operands through column-major cuBLAS: dequantPtr holds W(k, n) at flat k * N + n,
        // input X(m, k) at flat m * K + k, output Z(m, n) at flat m * N + n -> C_cm = W_cm * X_cm (OP_N, OP_N).
        if (dtype == DataType::HALF) {
            float alpha = 1.0f;
            float beta = 0.0f;
            gemmStatus = cublasGemmEx(handle,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         dequantPtr, CUDA_R_16F, N,
                         input->specialBuffer(), CUDA_R_16F, K,
                         &beta,
                         output->specialBuffer(), CUDA_R_16F, N,
                         CUBLAS_COMPUTE_32F,
                         tl_cublasLtDisabled ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            float alpha = 1.0f;
            float beta = 0.0f;
            gemmStatus = cublasSgemm(handle,
                         CUBLAS_OP_N, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         reinterpret_cast<const float*>(dequantPtr), N,
                         reinterpret_cast<const float*>(input->specialBuffer()), K,
                         &beta,
                         reinterpret_cast<float*>(output->specialBuffer()), N);
        }
    }

    if (dequantized != nullptr) {
        NDArray::registerSpecialUse({output}, {input, dequantized});
        // the GEMM above reads the dequantized weights: retire them on the stream, not by a plain delete
        MmulHelper::deleteTemporary(dequantized);
    }
    if (usingWorkspace) {
        NDArray::registerSpecialUse({workspace}, {});
    }

    if (gemmStatus != CUBLAS_STATUS_SUCCESS) {
        NDArray::registerSpecialUse({output}, {input, marlinWeights, scales});
        std::string msg = "marlinGemm cuda failed [cublas gemm]; Error code: [" + std::to_string(gemmStatus) + "]";
        THROW_EXCEPTION(msg.c_str());
    }

    if (!capturing) {
        DebugHelper::checkGlobalErrorCode("marlinGemm failed");
    }
    NDArray::registerSpecialUse({output}, {input, marlinWeights, scales});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
