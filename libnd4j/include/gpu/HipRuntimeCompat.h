/* ******************************************************************************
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

// Unified CUDA / AMD HIP runtime compatibility layer for single-source `.cu` kernels.
//
// On CUDA builds (!defined(SD_HIP) && !defined(__HIPCC__)):
//   Zero-overhead pass-through to <cuda_runtime.h> with thin wrappers for cross-CU
//   agent-scope atomics, dp4a, and spin-pause so shared kernels compile identically.
//
// On native HIP builds (defined(SD_HIP) || defined(__HIPCC__)):
//   Maps CUDA runtime types, error codes, streams, events, graphs (including the ROCm
//   hipGraphInstantiate dirty null-stream fence workaround), device FP8/FP16 helpers,
//   RDNA 2/3/3.5/4 architecture macros, and cross-CU agent-scope atomics onto AMD HIP.
//
// Portability patterns adapted from yassinsolim/caldera (MIT License).

#ifndef SD_GPU_HIP_RUNTIME_COMPAT_H
#define SD_GPU_HIP_RUNTIME_COMPAT_H

#include <cstddef>
#include <cstdint>

#if defined(SD_HIP) || defined(__HIPCC__)

#if defined(__HIP_PLATFORM_NVIDIA__)
#error "HipRuntimeCompat.h HIP mode requires AMD HIP (__HIP_PLATFORM_AMD__)"
#endif
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// ---- AMD RDNA architecture generation macros (device compilation) -----------
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || \
    defined(__gfx1036__)
#define SD_HIP_GFX103 1
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define SD_HIP_GFX11 1
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define SD_HIP_GFX12 1
#endif

#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif
#ifndef CUDART_CB
#define CUDART_CB
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif

// ---- Core CUDA -> HIP runtime type aliases ----------------------------------
using cudaError_t               = hipError_t;
using cudaStream_t              = hipStream_t;
using cudaEvent_t               = hipEvent_t;
using cudaGraph_t               = hipGraph_t;
using cudaGraphExec_t           = hipGraphExec_t;
using cudaGraphNode_t           = hipGraphNode_t;
using cudaDeviceProp            = hipDeviceProp_t;
using cudaMemcpyKind            = hipMemcpyKind;
using cudaStreamCaptureMode     = hipStreamCaptureMode;
using cudaStreamCaptureStatus   = hipStreamCaptureStatus;
using cudaDeviceAttr            = hipDeviceAttribute_t;
using cudaFuncAttributes        = hipFuncAttributes;
using cudaFuncAttribute         = hipFuncAttribute;
using cudaLimit                 = hipLimit_t;
using cudaPointerAttributes     = hipPointerAttribute_t;
using cudaMemoryType            = hipMemoryType;

// ---- Error codes ------------------------------------------------------------
inline constexpr cudaError_t cudaSuccess                       = hipSuccess;
inline constexpr cudaError_t cudaErrorNotReady                 = hipErrorNotReady;
inline constexpr cudaError_t cudaErrorMemoryAllocation         = hipErrorMemoryAllocation;
inline constexpr cudaError_t cudaErrorInvalidValue             = hipErrorInvalidValue;
inline constexpr cudaError_t cudaErrorInvalidDevice            = hipErrorInvalidDevice;
inline constexpr cudaError_t cudaErrorNotSupported             = hipErrorNotSupported;
inline constexpr cudaError_t cudaErrorStreamCaptureUnsupported = hipErrorStreamCaptureUnsupported;

// ---- Memcpy kinds & flags ---------------------------------------------------
inline constexpr cudaMemcpyKind cudaMemcpyHostToHost     = hipMemcpyHostToHost;
inline constexpr cudaMemcpyKind cudaMemcpyHostToDevice   = hipMemcpyHostToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToHost   = hipMemcpyDeviceToHost;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDefault        = hipMemcpyDefault;

inline constexpr unsigned int cudaStreamDefault      = hipStreamDefault;
inline constexpr unsigned int cudaStreamNonBlocking  = hipStreamNonBlocking;
inline constexpr unsigned int cudaEventDefault       = hipEventDefault;
inline constexpr unsigned int cudaEventDisableTiming = hipEventDisableTiming;
inline constexpr unsigned int cudaHostAllocDefault   = hipHostMallocDefault;
inline constexpr unsigned int cudaHostAllocPortable  = hipHostMallocPortable;
inline constexpr unsigned int cudaHostAllocMapped    = hipHostMallocMapped;
inline constexpr unsigned int cudaHostRegisterDefault  = hipHostRegisterDefault;
inline constexpr unsigned int cudaHostRegisterPortable = hipHostRegisterPortable;
inline constexpr unsigned int cudaHostRegisterMapped   = hipHostRegisterMapped;

inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeGlobal      = hipStreamCaptureModeGlobal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeThreadLocal = hipStreamCaptureModeThreadLocal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeRelaxed     = hipStreamCaptureModeRelaxed;

inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone        = hipStreamCaptureStatusNone;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusActive      = hipStreamCaptureStatusActive;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusInvalidated = hipStreamCaptureStatusInvalidated;

inline constexpr unsigned long long cudaGraphInstantiateFlagAutoFreeOnLaunch =
#if defined(hipGraphInstantiateFlagAutoFreeOnLaunch)
    hipGraphInstantiateFlagAutoFreeOnLaunch;
#else
    0ULL;
#endif

// ---- Error handling & device management -------------------------------------
inline const char* cudaGetErrorString(cudaError_t err) { return hipGetErrorString(err); }
inline const char* cudaGetErrorName(cudaError_t err) { return hipGetErrorName(err); }
inline cudaError_t cudaGetLastError() { return hipGetLastError(); }
inline cudaError_t cudaPeekAtLastError() { return hipPeekAtLastError(); }

inline cudaError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline cudaError_t cudaGetDevice(int* device) { return hipGetDevice(device); }
inline cudaError_t cudaSetDevice(int device) { return hipSetDevice(device); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    return hipGetDeviceProperties(prop, device);
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    return hipDeviceGetAttribute(value, attr, device);
}
inline cudaError_t cudaDeviceSynchronize() { return hipDeviceSynchronize(); }
inline cudaError_t cudaDeviceReset() { return hipDeviceReset(); }
inline cudaError_t cudaMemGetInfo(size_t* freeBytes, size_t* totalBytes) {
    return hipMemGetInfo(freeBytes, totalBytes);
}

// ---- Memory management & transfers ------------------------------------------
inline cudaError_t cudaMalloc(void** devPtr, size_t size) { return hipMalloc(devPtr, size); }
template <class T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
    return hipMalloc(reinterpret_cast<void**>(devPtr), size);
}
inline cudaError_t cudaFree(void* devPtr) { return hipFree(devPtr); }
inline cudaError_t cudaMallocHost(void** ptr, size_t size) { return hipHostMalloc(ptr, size); }
template <class T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), size);
}
inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
    return hipHostMalloc(ptr, size, flags);
}
template <class T>
inline cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), size, flags);
}
inline cudaError_t cudaFreeHost(void* ptr) { return hipHostFree(ptr); }
inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    return hipHostRegister(ptr, size, flags);
}
inline cudaError_t cudaHostUnregister(void* ptr) { return hipHostUnregister(ptr); }
inline cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream) {
    return hipMallocAsync(devPtr, size, stream);
}
template <class T>
inline cudaError_t cudaMallocAsync(T** devPtr, size_t size, cudaStream_t stream) {
    return hipMallocAsync(reinterpret_cast<void**>(devPtr), size, stream);
}
inline cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream) {
    return hipFreeAsync(devPtr, stream);
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return hipMemcpy(dst, src, count, kind);
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream = nullptr) {
    return hipMemcpyAsync(dst, src, count, kind, stream);
}
inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    return hipMemset(devPtr, value, count);
}
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) {
    return hipMemsetAsync(devPtr, value, count, stream);
}

// ---- Streams & Events -------------------------------------------------------
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return hipStreamCreate(s); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags) {
    return hipStreamCreateWithFlags(s, flags);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { return hipStreamDestroy(s); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return hipStreamSynchronize(s); }
inline cudaError_t cudaStreamQuery(cudaStream_t s) { return hipStreamQuery(s); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned int flags = 0) {
    return hipStreamWaitEvent(s, e, flags);
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return hipEventCreate(e); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int flags) {
    return hipEventCreateWithFlags(e, flags);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return hipEventDestroy(e); }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    return hipEventRecord(e, s);
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { return hipEventSynchronize(e); }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return hipEventQuery(e); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return hipEventElapsedTime(ms, start, end);
}

// ---- Graphs (includes ROCm hipGraphInstantiate null-stream fence fix) -------
inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    return hipStreamBeginCapture(stream, mode);
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
    return hipStreamEndCapture(stream, pGraph);
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus) {
    return hipStreamIsCapturing(stream, pCaptureStatus);
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
    return hipGraphGetNodes(graph, nodes, numNodes);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                        cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
    const cudaError_t e = hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
    // ROCm hipGraphInstantiate leaves the null stream's fence dirty, forcing subsequent calls on
    // blocking streams to inject a system-scope barrier; a non-blocking query clears it.
    if (e == hipSuccess) (void)hipStreamQuery(nullptr);
    return e;
}
inline cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                                 unsigned long long flags) {
    const cudaError_t e = hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
    if (e == hipSuccess) (void)hipStreamQuery(nullptr);
    return e;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    return hipGraphLaunch(graphExec, stream);
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    return hipGraphExecDestroy(graphExec);
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    return hipGraphDestroy(graph);
}

// ---- Device intrinsics compatibility ----------------------------------------
#if defined(__HIPCC__)
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(SD_HIP_GFX103)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
#if defined(SD_HIP_GFX103)
    return __builtin_amdgcn_udot4(a, b, c, false);
#else
    return static_cast<unsigned int>(__builtin_amdgcn_sudot4(
        false, static_cast<int>(a), false, static_cast<int>(b), static_cast<int>(c), false));
#endif
}

__device__ __forceinline__ void __nanosleep(unsigned int ns) {
    (void)ns;
    __builtin_amdgcn_s_sleep(2);
}

template <typename T>
__device__ __forceinline__ T __ldcv(const T* ptr) {
    return *ptr;
}

template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T val) {
    *ptr = val;
}

// CUDA *_sync warp shuffle & ballot compatibility (wave32 on RDNA 2/3/3.5/4)
#if !defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned, T var, int srcLane, int width = 32) {
    return __shfl(var, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned, T var, unsigned delta, int width = 32) {
    return __shfl_down(var, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned, T var, unsigned delta, int width = 32) {
    return __shfl_up(var, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned, T var, int laneMask, int width = 32) {
    return __shfl_xor(var, laneMask, width);
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned mask, int predicate) {
    return static_cast<unsigned int>(__ballot(predicate)) & mask;
}
__device__ __forceinline__ int __any_sync(unsigned, int predicate) {
    return __any(predicate);
}
__device__ __forceinline__ int __all_sync(unsigned, int predicate) {
    return __all(predicate);
}
__device__ __forceinline__ unsigned int __activemask() {
    return static_cast<unsigned int>(__ballot(1));
}
#endif
#endif  // __HIPCC__

#else  // !SD_HIP && !__HIPCC__ (CUDA pass-through)

#include <cuda_runtime.h>

#endif  // SD_HIP || __HIPCC__

/**
 * Route wave-uniform read-only pointers through AMD's scalar cache (K$ / SMEM, s_load_b32/b64)
 * on the disjoint kmcnt queue instead of crowding VMEM/TCP (vmcnt) and VGPRs (adapted from
 * mavizao/napkin mxfp4_delta_e8m0.h / qsahc_device.h). Plain const T* on CUDA and host.
 */
#if defined(__HIP_DEVICE_COMPILE__)
#define SD_SCALAR_CONST_PTR(T) const T __attribute__((address_space(4)))*
#else
#define SD_SCALAR_CONST_PTR(T) const T*
#endif

// ============================================================================
// Portable GPU device primitives (CUDA + native HIP)
// ============================================================================
namespace sd {
namespace gpu {

#if defined(__HIPCC__) || defined(__CUDACC__)

/**
 * Cast a wave-uniform device pointer into AMD's scalar constant address space (address_space(4))
 * via uintptr_t (required by Clang/HIP since direct reinterpret_cast across address spaces is
 * disallowed). Returns plain const T* on CUDA and host.
 */
template <typename T>
__device__ __forceinline__ SD_SCALAR_CONST_PTR(T) asScalarPtr(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return reinterpret_cast<SD_SCALAR_CONST_PTR(T)>(reinterpret_cast<uintptr_t>(ptr));
#else
    return ptr;
#endif
}

/**
 * LDS-only CTA barrier (adapted from mavizao/napkin barreira_lds).
 *
 * On AMD ROCm, __syncthreads() drains both lgkmcnt (LDS) and vmcnt (global VMEM), stalling
 * double-buffered global prefetches in flight across WMMA/MoE/attention loops. Waiting only on
 * lgkmcnt(0) before s_barrier orders LDS visibility while keeping global loads for k+1/k+2
 * fully in flight. Falls back to __syncthreads() on CUDA.
 */
__device__ __forceinline__ void syncLdsOnly() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#elif defined(__CUDACC__)
    __syncthreads();
#endif
}

/**
 * Pin a batch of 4 vector-register loads ahead of WMMA/ALU consumption without issuing an
 * instruction or stalling VALU/LDS like s_sched_barrier (adapted from mavizao/napkin
 * segurar_lote_K_QSA). Forces LLVM's AMDGPU scheduler to issue all 4 loads before any consumer.
 */
template <typename T>
__device__ __forceinline__ void pinLoadBatch4(T& v0, T& v1, T& v2, T& v3) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
#endif
}

/**
 * Cross-CU / device-scope atomic add.
 *
 * On AMD HIP, plain device atomics can stay workgroup-scoped or relaxed on RDNA 3/4
 * across compute units; __hip_atomic_fetch_add with __HIP_MEMORY_SCOPE_AGENT guarantees
 * agent-wide visibility across all CUs on the GPU. On CUDA, atomicAdd is device-scope.
 */
template <typename T>
__device__ __forceinline__ T atomicAddAgent(T* addr, T val) {
#if defined(__HIPCC__)
    return __hip_atomic_fetch_add(addr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(addr, val);
#endif
}

template <typename T>
__device__ __forceinline__ T atomicMaxAgent(T* addr, T val) {
#if defined(__HIPCC__)
    return __hip_atomic_fetch_max(addr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicMax(addr, val);
#endif
}

template <typename T>
__device__ __forceinline__ T atomicMinAgent(T* addr, T val) {
#if defined(__HIPCC__)
    return __hip_atomic_fetch_min(addr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicMin(addr, val);
#endif
}

template <typename T>
__device__ __forceinline__ T atomicExchAgent(T* addr, T val) {
#if defined(__HIPCC__)
    return __hip_atomic_exchange(addr, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicExch(addr, val);
#endif
}

template <typename T>
__device__ __forceinline__ T atomicLoadAcquireAgent(const T* addr) {
#if defined(__HIPCC__)
    return __hip_atomic_load(const_cast<T*>(addr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *reinterpret_cast<const volatile T*>(addr);
#endif
}

template <typename T>
__device__ __forceinline__ void atomicStoreReleaseAgent(T* addr, T val) {
#if defined(__HIPCC__)
    __hip_atomic_store(addr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    __threadfence();
    *reinterpret_cast<volatile T*>(addr) = val;
#endif
}

/**
 * Packed 4x int8 dot product: c + sum_{i=0..3} a[i] * b[i].
 * Uses sdot4 on RDNA 2, sudot4 on RDNA 3/3.5/4, and __dp4a on NVIDIA CUDA.
 */
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__HIPCC__)
#if defined(SD_HIP_GFX103)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int acc = c;
    acc += static_cast<int>(static_cast<int8_t>(a & 0xFF)) * static_cast<int>(static_cast<int8_t>(b & 0xFF));
    acc += static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF));
    acc += static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF));
    acc += static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
    return acc;
#endif
}

/**
 * Backoff hint while polling cross-CU / host-device doorbell flags.
 */
__device__ __forceinline__ void spinPause() {
#if defined(__HIPCC__)
    __builtin_amdgcn_s_sleep(2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

#endif  // __HIPCC__ || __CUDACC__

}  // namespace gpu
}  // namespace sd

#endif  // SD_GPU_HIP_RUNTIME_COMPAT_H
