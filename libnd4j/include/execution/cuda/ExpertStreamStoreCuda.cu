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

#include <execution/ExpertStreamStore.h>
#include <array/NDArray.h>
#include <cuda_runtime.h>
#include <helpers/logger.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace sd {
namespace execution {

namespace {

template <typename T>
SD_KERNEL void expertAccumulateKernel_(T* __restrict__ dst, const T* __restrict__ src, LongType n) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = idx; i < n; i += stride) {
        const float sum = static_cast<float>(dst[i]) + static_cast<float>(src[i]);
        dst[i] = static_cast<T>(sum);
    }
}

template <>
SD_KERNEL void expertAccumulateKernel_<double>(double* __restrict__ dst, const double* __restrict__ src, LongType n) {
    const LongType idx = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
    const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
    for (LongType i = idx; i < n; i += stride) {
        dst[i] += src[i];
    }
}

struct PerDeviceTransferState {
    cudaStream_t h2dStream = nullptr;
    cudaEvent_t h2dDoneEvent = nullptr;
};

class CudaExpertDeviceBackend final : public ExpertDeviceBackend {
public:
    CudaExpertDeviceBackend() = default;

    ~CudaExpertDeviceBackend() override {
        std::lock_guard<std::mutex> lock(_mu);
        for (auto& kv : _devState) {
            cudaSetDevice(kv.first);
            if (kv.second.h2dDoneEvent != nullptr) {
                cudaEventDestroy(kv.second.h2dDoneEvent);
            }
            if (kv.second.h2dStream != nullptr) {
                cudaStreamDestroy(kv.second.h2dStream);
            }
        }
        _devState.clear();
    }

    bool isCuda() const override { return true; }

    bool isUnifiedMemory(int deviceId) const override {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, deviceId) == cudaSuccess && integrated != 0) {
            return true;
        }
        // Grace-Hopper / coherent host-memory SoC: pageableMemoryAccessUsesHostPageTables == 1
        int hostPageTables = 0;
        if (cudaDeviceGetAttribute(&hostPageTables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, deviceId) == cudaSuccess
            && hostPageTables != 0) {
            return true;
        }
        return false;
    }

    void* allocateDevice(size_t bytes, bool unified, int deviceId) override {
        if (bytes == 0) return nullptr;
        cudaError_t err = cudaSetDevice(deviceId);
        if (err != cudaSuccess) {
            sd_printf("ExpertStreamStoreCuda: cudaSetDevice(%d) failed: %s\n", deviceId, cudaGetErrorString(err));
            return nullptr;
        }
        void* ptr = nullptr;
        if (unified) {
            err = cudaMallocManaged(&ptr, bytes, cudaMemAttachGlobal);
            if (err == cudaSuccess) {
                // Advise preferred location for fast GPU & CPU access when supported.
                int concurrentManaged = 0;
                if (cudaDeviceGetAttribute(&concurrentManaged, cudaDevAttrConcurrentManagedAccess, deviceId) == cudaSuccess
                    && concurrentManaged != 0) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
                    cudaMemLocation loc{};
                    loc.type = cudaMemLocationTypeDevice;
                    loc.id = deviceId;
                    cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, loc);
#else
                    cudaMemAdvise(ptr, bytes, cudaMemAdviseSetAccessedBy, deviceId);
#endif
                }
            }
        } else {
            err = cudaMalloc(&ptr, bytes);
        }
        if (err != cudaSuccess) {
            sd_printf("ExpertStreamStoreCuda: device alloc (%zu bytes, unified=%d) failed: %s\n",
                      bytes, unified ? 1 : 0, cudaGetErrorString(err));
            return nullptr;
        }
        return ptr;
    }

    void freeDevice(void* ptr, bool /*unified*/, int deviceId) override {
        if (ptr == nullptr) return;
        cudaSetDevice(deviceId);
        cudaFree(ptr);
    }

    void* allocatePinnedHost(size_t bytes) override {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
        if (err == cudaSuccess && ptr != nullptr) {
            return ptr;
        }
        // Fallback to 4 KiB-aligned page-locked-free host memory if pinned quota is exhausted.
#if defined(_WIN32)
        return _aligned_malloc(bytes, 4096);
#else
        if (posix_memalign(&ptr, 4096, bytes) != 0) return nullptr;
        return ptr;
#endif
    }

    void freePinnedHost(void* ptr) override {
        if (ptr == nullptr) return;
        cudaPointerAttributes attrs{};
        if (cudaPointerGetAttributes(&attrs, ptr) == cudaSuccess && attrs.type == cudaMemoryTypeHost) {
            cudaFreeHost(ptr);
            return;
        }
        cudaGetLastError();  // clear any non-CUDA-pointer query error
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }

    bool copyH2DAsync(void* dstDevice, const void* srcHost, size_t bytes, int deviceId) override {
        if (bytes == 0) return true;
        if (dstDevice == nullptr || srcHost == nullptr) return false;
        cudaError_t err = cudaSetDevice(deviceId);
        if (err != cudaSuccess) return false;
        PerDeviceTransferState* st = ensureState(deviceId);
        if (st == nullptr) return false;
        err = cudaMemcpyAsync(dstDevice, srcHost, bytes, cudaMemcpyHostToDevice, st->h2dStream);
        if (err != cudaSuccess) {
            sd_printf("ExpertStreamStoreCuda: cudaMemcpyAsync H2D (%zu bytes) failed: %s\n",
                      bytes, cudaGetErrorString(err));
            return false;
        }
        return true;
    }

    void recordH2DDone(int deviceId) override {
        cudaSetDevice(deviceId);
        PerDeviceTransferState* st = ensureState(deviceId);
        if (st != nullptr && st->h2dDoneEvent != nullptr && st->h2dStream != nullptr) {
            cudaEventRecord(st->h2dDoneEvent, st->h2dStream);
        }
    }

    void waitH2DOnStream(LaunchContext* computeCtx, int deviceId) override {
        cudaSetDevice(deviceId);
        PerDeviceTransferState* st = ensureState(deviceId);
        if (st == nullptr || st->h2dDoneEvent == nullptr) return;
        cudaStream_t computeStream = nullptr;
        if (computeCtx != nullptr && computeCtx->getCudaStream() != nullptr) {
            computeStream = *computeCtx->getCudaStream();
        }
        cudaStreamWaitEvent(computeStream, st->h2dDoneEvent, 0);
    }

    void syncH2DHost(int deviceId) override {
        cudaSetDevice(deviceId);
        PerDeviceTransferState* st = ensureState(deviceId);
        if (st != nullptr && st->h2dStream != nullptr) {
            cudaStreamSynchronize(st->h2dStream);
        }
    }

    void accumulateInto(LaunchContext* computeCtx, NDArray* dst, NDArray* src) override {
        if (dst == nullptr || src == nullptr) return;
        const LongType n = dst->lengthOf();
        if (n <= 0) return;

        NDArray::prepareSpecialUse({dst}, {dst, src});
        cudaStream_t stream = nullptr;
        if (computeCtx != nullptr && computeCtx->getCudaStream() != nullptr) {
            stream = *computeCtx->getCudaStream();
        }
        const int threads = 256;
        const int blocks = static_cast<int>(std::min<LongType>((n + threads - 1) / threads, 65535));

        switch (dst->dataType()) {
            case DataType::FLOAT32:
                expertAccumulateKernel_<float><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<float*>(dst->specialBuffer()),
                    reinterpret_cast<const float*>(src->specialBuffer()), n);
                break;
            case DataType::HALF:
                expertAccumulateKernel_<float16><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<float16*>(dst->specialBuffer()),
                    reinterpret_cast<const float16*>(src->specialBuffer()), n);
                break;
            case DataType::BFLOAT16:
                expertAccumulateKernel_<bfloat16><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<bfloat16*>(dst->specialBuffer()),
                    reinterpret_cast<const bfloat16*>(src->specialBuffer()), n);
                break;
            case DataType::DOUBLE:
                expertAccumulateKernel_<double><<<blocks, threads, 0, stream>>>(
                    reinterpret_cast<double*>(dst->specialBuffer()),
                    reinterpret_cast<const double*>(src->specialBuffer()), n);
                break;
            default:
                break;
        }
        NDArray::registerSpecialUse({dst}, {dst, src});
    }

    bool copyD2H(void* dstHost, const void* srcDevice, size_t bytes, LaunchContext* ctx) override {
        if (bytes == 0) return true;
        cudaStream_t stream = nullptr;
        if (ctx != nullptr && ctx->getCudaStream() != nullptr) {
            stream = *ctx->getCudaStream();
        }
        cudaError_t err = cudaMemcpyAsync(dstHost, srcDevice, bytes, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return false;
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool copyH2DSync(void* dstDevice, const void* srcHost, size_t bytes, LaunchContext* ctx) override {
        if (bytes == 0) return true;
        cudaStream_t stream = nullptr;
        if (ctx != nullptr && ctx->getCudaStream() != nullptr) {
            stream = *ctx->getCudaStream();
        }
        cudaError_t err = cudaMemcpyAsync(dstDevice, srcHost, bytes, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return false;
        return true;
    }

private:
    PerDeviceTransferState* ensureState(int deviceId) {
        std::lock_guard<std::mutex> lock(_mu);
        auto it = _devState.find(deviceId);
        if (it != _devState.end()) return &it->second;
        PerDeviceTransferState st{};
        cudaSetDevice(deviceId);
        if (cudaStreamCreateWithFlags(&st.h2dStream, cudaStreamNonBlocking) != cudaSuccess) {
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&st.h2dDoneEvent, cudaEventDisableTiming) != cudaSuccess) {
            cudaStreamDestroy(st.h2dStream);
            return nullptr;
        }
        auto res = _devState.emplace(deviceId, st);
        return &res.first->second;
    }

    std::mutex _mu;
    std::unordered_map<int, PerDeviceTransferState> _devState;
};

}  // namespace

std::unique_ptr<ExpertDeviceBackend> createCudaExpertDeviceBackend() {
    return std::unique_ptr<ExpertDeviceBackend>(new CudaExpertDeviceBackend());
}

}  // namespace execution
}  // namespace sd
