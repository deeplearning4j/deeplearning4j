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
// @author raver119@gmail.com
//

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>
#include <cusparse_v2.h>
#include <execution/AffinityManager.h>
#include <execution/ZludaRuntime.h>
#include <string>
#include <helpers/logger.h>
#include <mutex>
#include <system/Environment.h>

#include "../cublasHelper.h"
#include "config.h"
#include <array/DataBuffer.h>
#include <atomic>
#include <graph/DspDiagnostics.h>
#include <utility>
#include <vector>

#if HAVE_CUDNN
#include <cudnn.h>
#endif

namespace sd {
std::mutex CublasHelper::_mutex;

namespace {
// cuBLAS handles are not thread-safe, so every thread uses its own. Creating one allocates the
// handle's default workspace in device memory (about 64 MB on sm_12x), and destroying one
// synchronizes the device, which invalidates a stream capture open on any other thread. So a
// thread never destroys its handle: when it exits or moves to another device it returns the
// handle here, and a thread that needs a handle takes a returned one before creating one. Live
// handles per device are then bounded by the peak number of threads using cuBLAS on it at once,
// not by the number of threads that ever did.
template <typename H>
class RetiredHandles {
 public:
  void put(int deviceId, H handle) {
    std::lock_guard<std::mutex> lock(_lock);
    _handles.emplace_back(deviceId, handle);
  }

  bool take(int deviceId, H* handle) {
    std::lock_guard<std::mutex> lock(_lock);
    for (size_t e = _handles.size(); e-- > 0;) {
      if (_handles[e].first == deviceId) {
        *handle = _handles[e].second;
        _handles[e] = _handles.back();
        _handles.pop_back();
        return true;
      }
    }
    return false;
  }

 private:
  std::mutex _lock;
  std::vector<std::pair<int, H>> _handles;
};

// Heap-allocated and never destroyed: threads may exit, and return their handles here, while
// static destructors run at process exit.
RetiredHandles<cublasHandle_t*>& retiredCublasHandles() {
  static auto* handles = new RetiredHandles<cublasHandle_t*>();
  return *handles;
}

RetiredHandles<cublasLtHandle_t>& retiredCublasLtHandles() {
  static auto* handles = new RetiredHandles<cublasLtHandle_t>();
  return *handles;
}

// The calling thread's cuBLAS handle and the state handle() tracks for it. Retiring makes no
// CUDA call, so it is safe from the thread-exit path.
struct ThreadCublasHandle {
  cublasHandle_t* handle = nullptr;
  int deviceId = -1;
  int smMajor = -1;
  int appliedMode = -1;  // CublasMathModeState

  void retire() {
    if (handle != nullptr) retiredCublasHandles().put(deviceId, handle);
    handle = nullptr;
    deviceId = -1;
    smMajor = -1;
    appliedMode = -1;
  }

  ~ThreadCublasHandle() { retire(); }
};

struct ThreadCublasLtHandle {
  cublasLtHandle_t handle = nullptr;
  int deviceId = -1;
  bool available = true;

  void retire() {
    if (handle != nullptr) retiredCublasLtHandles().put(deviceId, handle);
    handle = nullptr;
    deviceId = -1;
  }

  ~ThreadCublasLtHandle() { retire(); }
};

thread_local ThreadCublasHandle tl_cublas;
thread_local ThreadCublasLtHandle tl_cublasLt;

// Every cuBLAS handle this file creates or recycles runs with atomics disallowed: a routine that accumulates through
// atomic adds sums in whatever order its blocks finish, so its bits differ from run to run. NVIDIA's default is the
// same (CUBLAS_ATOMICS_NOT_ALLOWED), but the mode is set rather than assumed: a recycled handle carries whatever its
// previous owner left in it. Where the runtime does not expose the knob (ZLUDA) nothing can be set and the vendor
// default stays; the DSP diagnostics record that per handle.
cublasStatus_t disallowCublasAtomics(cublasHandle_t handle) {
  if (!zluda::supportsCublasAtomicsMode()) {
    DSP_DIAG(EXECUTE, "CUBLAS_ATOMICS_MODE: handle %p keeps the vendor atomics default (mode not settable here)",
             (void*)handle);
    return CUBLAS_STATUS_SUCCESS;
  }
  return cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED);
}

// ADR-0159 B6 item (B): the same retire-not-destroy, thread-local pool shape as
// ThreadCublasHandle/RetiredHandles above, for cuDNN and cuSOLVER. retire() makes no CUDA call
// (mutex + vector push only), so it is just as safe from TLS teardown as cuBLAS's.
#if HAVE_CUDNN
RetiredHandles<cudnnHandle_t*>& retiredCudnnHandles() {
  static auto* handles = new RetiredHandles<cudnnHandle_t*>();
  return *handles;
}

struct ThreadCudnnHandle {
  cudnnHandle_t* handle = nullptr;
  int deviceId = -1;

  void retire() {
    if (handle != nullptr) retiredCudnnHandles().put(deviceId, handle);
    handle = nullptr;
    deviceId = -1;
  }

  ~ThreadCudnnHandle() { retire(); }
};
thread_local ThreadCudnnHandle tl_cudnn;
#endif

#if !defined(HAVE_ZLUDA)
RetiredHandles<cusolverDnHandle_t*>& retiredCusolverHandles() {
  static auto* handles = new RetiredHandles<cusolverDnHandle_t*>();
  return *handles;
}

struct ThreadCusolverHandle {
  cusolverDnHandle_t* handle = nullptr;
  int deviceId = -1;

  void retire() {
    if (handle != nullptr) retiredCusolverHandles().put(deviceId, handle);
    handle = nullptr;
    deviceId = -1;
  }

  ~ThreadCusolverHandle() { retire(); }
};
thread_local ThreadCusolverHandle tl_cusolver;
#endif
}  // namespace

static void* handle_() {
  // Before the first cublasCreate: the ZLUDA path's GEMM handles are rocBLAS handles created inside
  // ZLUDA's cublasCreate_v2, and rocBLAS runs with atomics ALLOWED by default (AMD's own statement,
  // rocBLAS issue #1459) — non-deterministic. The documented per-process route is the
  // ROCBLAS_DEFAULT_ATOMICS_MODE environment variable (0 = rocblas_atomics_not_allowed), which
  // rocBLAS reads at rocblas_create_handle; ZLUDA's cublasSetAtomicsMode is the NOT_SUPPORTED stub
  // and rocblas_set_atomics_mode is not in its rocBLAS vtable, so the env var is the one knob that
  // reaches those handles. Only ever set when the process carries none of its own.
  const int rocblasAtomics = zluda::configureRocblasAtomicsDefault();
  if (rocblasAtomics != 0) {
    DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: ZLUDA rocBLAS atomics default %s via "
             "ROCBLAS_DEFAULT_ATOMICS_MODE=0 (1 = set by libnd4j, 2 = the process carried its own "
             "value; the knob is per-handle-creation, before any cublasCreate)",
             rocblasAtomics == 2 ? "carried" : "set");
  }
  auto _handle = new cublasHandle_t();
  auto status = cublasCreate_v2(_handle);  // initialize CUBLAS context
  if (status != CUBLAS_STATUS_SUCCESS) {
    // No handle was created: only its box is freed.
    delete _handle;
    std::string msg = "cuBLAS handle creation failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  status = disallowCublasAtomics(*_handle);
  if (status != CUBLAS_STATUS_SUCCESS) {
    // The handle exists. It goes to the pool rather than leaking (this file never destroys a cuBLAS handle: destroying
    // one synchronizes the device); the per-thread path that takes it sets its atomics mode again before use.
    retiredCublasHandles().put(AffinityManager::currentDeviceId(), _handle);
    std::string msg = "cuBLAS handle atomics mode setup failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  // Enable TF32 math mode on sm_80+ (Ampere and later) when configured.
  // TF32 uses tensor cores for FP32 GEMMs with 10-bit mantissa precision,
  // providing significant speedup for compute-bound operations.
  if (sd::Environment::getInstance().cublasTf32Enabled()) {
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    if (prop.major >= 8) {
      cublasSetMathMode(*_handle, zluda::cublasHandleMathMode(CUBLAS_TF32_TENSOR_OP_MATH));
    }
  }

  return reinterpret_cast<void*>(_handle);
}

#if !defined(HAVE_ZLUDA)
static void* solver_() {
  auto cusolverH = new cusolverDnHandle_t();
  auto status = cusolverDnCreate(cusolverH);
  if (status != CUSOLVER_STATUS_SUCCESS) {
    delete cusolverH;
    std::string msg = "cuSolver handle creation failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  return cusolverH;
}
#endif

static void* cudnn_() {
#if HAVE_CUDNN
  auto cudnnH = new cudnnHandle_t();
  auto status = cudnnCreate(cudnnH);
  if (status != CUDNN_STATUS_SUCCESS) {
    // No handle was created: only its box is freed.
    delete cudnnH;
    std::string msg = "cuDNN handle creation failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  return cudnnH;
#else
  return nullptr;
#endif
}

static void* sparse_() {
  auto sparseH = new cusparseHandle_t();
  auto status = cusparseCreate(sparseH);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    std::string msg = "cuSPARSE handle creation failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  return sparseH;
}

static void destroyHandle_(void* handle) {
  auto ch = reinterpret_cast<cublasHandle_t*>(handle);
  auto status = cublasDestroy_v2(*ch);
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::string msg = "cuBLAS handle destruction failed !; Error code: [" + std::to_string(status) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  delete ch;
}

CublasHelper::CublasHelper() {
  auto numDevices = AffinityManager::numberOfDevices();
  auto currentDevice = AffinityManager::currentDeviceId();
  _cache.resize(numDevices);
  _solvers.resize(numDevices, nullptr);
  _cudnn.resize(numDevices);
  _sparse.resize(numDevices, nullptr);
  try {
    for (int e = 0; e < numDevices; e++) {
      AffinityManager::setCurrentNativeDevice(e);

      _cache[e] = handle_();
      _cudnn[e] = cudnn_();
      // _solvers[e] is created only when a solver-backed operation requests it.
      // ZLUDA supports the CUDA execution path without implementing cuSolver,
      // so ordinary array allocation must not probe that optional library.
      // _sparse[e] is lazily created on first use via sparseHandle(int deviceId)
    }
  } catch (...) {
    // A device's handle could not be created. getInstance publishes no instance, so its next call constructs again;
    // the handles this attempt already created go to the pools the per-thread paths take from (never destroyed:
    // destroying one synchronizes the device), and the caller's device is restored, so a retry leaks nothing.
    for (int e = 0; e < numDevices; e++) {
      if (_cache[e] != nullptr) retiredCublasHandles().put(e, reinterpret_cast<cublasHandle_t*>(_cache[e]));
      _cache[e] = nullptr;
#if HAVE_CUDNN
      if (_cudnn[e] != nullptr) retiredCudnnHandles().put(e, reinterpret_cast<cudnnHandle_t*>(_cudnn[e]));
#endif
      _cudnn[e] = nullptr;
    }
    AffinityManager::setCurrentNativeDevice(currentDevice);
    throw;
  }

  // don't forget to restore back original device
  AffinityManager::setCurrentNativeDevice(currentDevice);
}

CublasHelper::~CublasHelper() {
  // The legacy cuBLAS cache keeps its process-lifetime ownership, and thread handles are
  // recycled through retiredCublasHandles() rather than destroyed; only optional per-device
  // handles are owned here.

#if !defined(HAVE_ZLUDA)
  // Destroy only handles that were requested and successfully created.
  for (int e = 0; e < static_cast<int>(_solvers.size()); e++) {
    if (_solvers[e] != nullptr) {
      auto* solverHandle = reinterpret_cast<cusolverDnHandle_t*>(_solvers[e]);
      cusolverDnDestroy(*solverHandle);
      delete solverHandle;
      _solvers[e] = nullptr;
    }
  }
#endif

  // Destroy any lazily-created cuSPARSE handles
  for (int e = 0; e < static_cast<int>(_sparse.size()); e++) {
    if (_sparse[e] != nullptr) {
      auto* sp = reinterpret_cast<cusparseHandle_t*>(_sparse[e]);
      cusparseDestroy(*sp);
      delete sp;
      _sparse[e] = nullptr;
    }
  }
}

CublasHelper& CublasHelper::getInstance() {
  // Published only after the constructor returns: a constructor that throws leaves it null and the next call
  // constructs again (std::call_once's retry after a throw is not relied on, libstdc++ PR 66146). On the per-op path
  // this is one acquire load and the null check, no lock; both statics are constant-initialized. The lock is held
  // across the construction, so no two are built.
  static std::atomic<CublasHelper*> instance{nullptr};
  CublasHelper* current = instance.load(std::memory_order_acquire);
  if (current != nullptr) return *current;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  current = instance.load(std::memory_order_relaxed);
  if (current == nullptr) {
    current = new CublasHelper();
    instance.store(current, std::memory_order_release);
  }
  return *current;
}

void CublasHelper::applyTf32Mode(bool enable) {
  // Thread-local handles get TF32 applied lazily in handle() via tl_tf32Applied.
  // This method is kept for any code that still references the legacy _cache handles.
  for (int e = 0; e < _cache.size(); e++) {
    auto handle = _cache[e];
    if (handle == nullptr) continue;
    auto ch = reinterpret_cast<cublasHandle_t*>(handle);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, e);
    if (prop.major >= 8) {
      cublasSetMathMode(*ch, zluda::cublasHandleMathMode(enable ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    }
  }
}

void* CublasHelper::cudnn() {
  auto deviceId = AffinityManager::currentDeviceId();
  if (deviceId < 0 || deviceId >= _cudnn.size()) {
    std::string msg = "requested deviceId doesn't look valid for cuDNN; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  auto handle = _cudnn[deviceId];
  if (handle == nullptr) {
    sd_printf("WARNING: cuDNN handle is null for device %d\n", deviceId);
  }
  return handle;
}

// ADR-0159 B6 item (B): thread-local counterpart of cudnn() above -- see cublasHelper.h's doc
// comment on this method. One cudnnHandle_t per (thread, device), never shared, so boundVendorHandle
// callers need no lock around setStream+enqueue. Does not touch _cudnn/cudnn_()'s per-device eager
// construction above; cudnn_() is reused only to create a handle, never to read/write _cudnn.
void* CublasHelper::cudnnThreadLocal(int deviceId) {
#if HAVE_CUDNN
  if (deviceId < 0 || deviceId >= static_cast<int>(_cudnn.size())) {
    std::string msg =
        "requested deviceId doesn't look valid for cuDNN; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  auto& tl = tl_cudnn;
  if (tl.handle == nullptr || tl.deviceId != deviceId) {
    // First call on this thread, or the thread moved to another device: the old handle goes back
    // to the pool rather than being destroyed (cudnnDestroy synchronizes the device, which would
    // invalidate a graph capture another thread has open on it -- same hazard as cuBLAS's handle()).
    tl.retire();

    cudnnHandle_t* handle = nullptr;
    if (!retiredCudnnHandles().take(deviceId, &handle)) {
      handle = reinterpret_cast<cudnnHandle_t*>(cudnn_());
    }
    tl.handle = handle;
    tl.deviceId = deviceId;
  }
  return tl.handle;
#else
  return nullptr;
#endif
}

void* CublasHelper::sparseHandle() {
  auto deviceId = AffinityManager::currentDeviceId();
  return sparseHandle(deviceId);
}

void* CublasHelper::sparseHandle(int deviceId) {
  if (deviceId < 0 || deviceId >= static_cast<int>(_sparse.size())) {
    std::string msg = "requested deviceId doesn't look valid for cuSPARSE; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  // Lazy creation under mutex: double-checked locking to avoid unnecessary lock
  // on the hot path. cuSPARSE handles are NOT thread-safe so callers must
  // serialize their own handle usage; here we only guard the one-time creation.
  if (_sparse[deviceId] == nullptr) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_sparse[deviceId] == nullptr) {
      auto savedDevice = AffinityManager::currentDeviceId();
      AffinityManager::setCurrentNativeDevice(deviceId);
      _sparse[deviceId] = sparse_();
      AffinityManager::setCurrentNativeDevice(savedDevice);
    }
  }

  return _sparse[deviceId];
}

void* CublasHelper::handle() {
  auto deviceId = AffinityManager::currentDeviceId();
  return handle(deviceId);
}

void* CublasHelper::existingHandle() {
  auto& tl = tl_cublas;
  if (tl.handle == nullptr || tl.deviceId != AffinityManager::currentDeviceId()) return nullptr;
  // Callers set the math mode explicitly (plan entry/exit), exactly as the caller-managed branch
  // of handle(int) records: forget the tracked mode so the next handle() acquisition re-applies
  // the policy mode instead of trusting a value the explicit set has replaced.
  tl.appliedMode = -1;
  return reinterpret_cast<void*>(tl.handle);
}

void* CublasHelper::solver() {
#if defined(HAVE_ZLUDA)
  // ZLUDA does not expose the cuSolver ABI. Keep the public capability boundary
  // but compile every cuSolver symbol out of the AMD-only classifier.
  return nullptr;
#else
  // cuSolver is an optional backend capability. ZLUDA implements the CUDA ABI
  // used by ordinary ND4J operations but not cuSolver, so do not probe it while
  // constructing a launch context.
  if (!zluda::supportsCusolver()) {
    return nullptr;
  }

  auto deviceId = AffinityManager::currentDeviceId();
  if (deviceId < 0 || deviceId >= _solvers.size()) {
    std::string msg = "requested deviceId doesn't look valid for cuSolver; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  // cuSolver is optional for most CUDA operations and is not implemented by
  // every CUDA ABI provider (notably ZLUDA). Create its handle only when an
  // operation such as SVD or LUP explicitly asks for it. Always take the lock:
  // reading and writing a plain vector slot outside the lock would be a data
  // race during first use from concurrent threads.
  std::lock_guard<std::mutex> lock(_mutex);
  if (_solvers[deviceId] == nullptr) {
    // deviceId is the current device by construction, so solver_() binds the
    // handle to the same context without any process-global device switching.
    _solvers[deviceId] = solver_();
  }
  return _solvers[deviceId];
#endif
}

// ADR-0159 B6 item (B): thread-local counterpart of solver() above -- see cublasHelper.h's doc
// comment on this method and cudnnThreadLocal's comment just above for the shared rationale.
// Deliberately does NOT touch _solvers/solver_()'s per-device lazy-singleton shape above:
// CublasLazySolverContractTest.cmake greps cublasHelper.cu for that shape's exact literal lines
// (the lazy, never-eager cuSolver-creation discipline that keeps ZLUDA, which has no cuSolver ABI,
// from being probed at CublasHelper construction time); this is an additive path alongside it, one
// cusolverDnHandle_t per (thread, device) instead of one per device shared by every thread.
void* CublasHelper::solverThreadLocal(int deviceId) {
#if defined(HAVE_ZLUDA)
  return nullptr;
#else
  if (!zluda::supportsCusolver()) return nullptr;
  if (deviceId < 0 || deviceId >= static_cast<int>(_solvers.size())) {
    std::string msg =
        "requested deviceId doesn't look valid for cuSolver; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  auto& tl = tl_cusolver;
  if (tl.handle == nullptr || tl.deviceId != deviceId) {
    // Same retire-not-destroy policy as cuDNN/cuBLAS above: cusolverDnDestroy synchronizes the
    // device, which would invalidate a graph capture open on another thread.
    tl.retire();

    cusolverDnHandle_t* handle = nullptr;
    if (!retiredCusolverHandles().take(deviceId, &handle)) {
      handle = reinterpret_cast<cusolverDnHandle_t*>(solver_());
    }
    tl.handle = handle;
    tl.deviceId = deviceId;
  }
  return tl.handle;
#endif
}

void* CublasHelper::handle(int deviceId) {
  if (deviceId < 0 || deviceId >= _cache.size()) {
    std::string msg = "requested deviceId doesn't look valid for cuBLAS; Error code: [" + std::to_string(deviceId) + "]";
    THROW_EXCEPTION(msg.c_str());
  }

  // Thread-local cuBLAS handle per (thread, device) pair.
  // cuBLAS handles carry mutable state (stream, math mode, workspace) and are
  // explicitly NOT thread-safe (NVIDIA docs). Sharing a single handle across
  // concurrent sd.output() threads causes races: thread A sets stream/workspace,
  // thread B overwrites them, thread A launches GEMM on the wrong stream →
  // CUDA error 906 (cudaErrorLaunchFailure).
  // One handle per thread, not per (thread, device): switching devices retires the
  // previous device's handle into the process-wide pool (RetiredHandles above) rather
  // than destroying it, because cublasDestroy synchronizes that device and so would
  // invalidate a graph capture another thread has open on it. retire() makes no CUDA
  // call (mutex + vector push only), so it is safe even from ThreadCublasHandle's
  // destructor during TLS teardown — see helpers/cuda/ThreadCudaHandleRetirement.h for
  // the general hazard this same no-CUDA-call-from-a-TLS-destructor discipline guards
  // against. Live handles per device are bounded by the peak number of threads using
  // cuBLAS on it at once, not by the number of threads that ever did.
  auto& tl = tl_cublas;
  if (tl.handle == nullptr || tl.deviceId != deviceId) {
    // First call on this thread, or the thread moved to another device: the old handle goes
    // back to the pool rather than being destroyed (see RetiredHandles).
    tl.retire();

    cublasHandle_t* handle = nullptr;
    if (retiredCublasHandles().take(deviceId, &handle)) {
      // Put the handle back in the state cublasCreate leaves it in: the previous owner's
      // stream may be destroyed, its workspace freed, and its math mode is not ours.
      // cublasSetStream also resets the workspace to the handle's default pool.
      auto status = cublasSetStream_v2(*handle, nullptr);
      if (status == CUBLAS_STATUS_SUCCESS) status = cublasSetMathMode(*handle, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
      if (status != CUBLAS_STATUS_SUCCESS) {
        std::string msg = "resetting a reused cuBLAS handle failed; Error code: [" + std::to_string(status) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
    } else {
      // Before this cublasCreate too: a thread whose first handle is created lazily must not have run
      // before the env var was set (handle_() above covers the constructor's eager handles; this covers
      // every later per-thread creation, and the setter is idempotent and only-when-unset).
      zluda::configureRocblasAtomicsDefault();
      handle = new cublasHandle_t();
      auto status = cublasCreate_v2(handle);
      if (status != CUBLAS_STATUS_SUCCESS) {
        delete handle;
        std::string msg = "thread-local cuBLAS handle creation failed; Error code: [" + std::to_string(status) + "]";
        THROW_EXCEPTION(msg.c_str());
      }
    }
    // New or recycled, the handle's atomics mode is set here, in the one place every per-thread handle passes
    // through, rather than assumed from cublasCreate's default or from what a previous owner left in it.
    const cublasStatus_t atomicsStatus = disallowCublasAtomics(*handle);
    if (atomicsStatus != CUBLAS_STATUS_SUCCESS) {
      // This thread does not keep a handle it could not configure: it goes back to the pool.
      retiredCublasHandles().put(deviceId, handle);
      DSP_THROW(EXECUTE, "thread-local cuBLAS handle: setting the atomics mode failed; Error code: [%d]",
                static_cast<int>(atomicsStatus));
    }
    // New or recycled, the handle's math mode carries the reduced-precision-reduction disallow flag here, in the
    // same one place every per-thread handle passes through (the same discipline as the atomics mode above):
    // without the flag cuBLAS may reduce split-K partials in the OUTPUT type when it is narrower than the
    // compute type (HALF or BF16 output under CUBLAS_COMPUTE_32F) — the narrower intermediate ADR-0184 §5
    // forbids. The lazy policy below re-sets the mode through the same helper whenever the process's policy
    // changes, so the flag rides every mode this handle ever carries. ZLUDA keeps the plain base mode
    // (supportsCublasReducedPrecisionReductionFlag is false there) and rocBLAS keeps its own reduction default.
    const cublasStatus_t mathStatus = cublasSetMathMode(*handle, zluda::cublasHandleMathMode(CUBLAS_DEFAULT_MATH));
    if (mathStatus != CUBLAS_STATUS_SUCCESS) {
      // This thread does not keep a handle it could not configure: it goes back to the pool.
      retiredCublasHandles().put(deviceId, handle);
      DSP_THROW(EXECUTE, "thread-local cuBLAS handle: setting the math mode failed; Error code: [%d]",
                static_cast<int>(mathStatus));
    }
    tl.handle = handle;
    tl.deviceId = deviceId;
  }

  // Lazily converge THIS thread's handle to the mode the process currently
  // requires. Three states, priority order:
  //   PEDANTIC — a deterministic window is open (DSP plan execution whose
  //              ModeContract requires bit-reproducible GEMMs). Handles are
  //              thread-local, so the window must be applied at ACQUISITION:
  //              the plan thread's platformBeginExecution cannot reach the
  //              handles of executor/pool threads that dispatch gap GEMMs —
  //              they inherited fresh DEFAULT/TF32 handles and drifted vs the
  //              PEDANTIC reference (batch-only, bit-identical ~1e-2 on
  //              norm-heavy graphs).
  //   caller-managed — tl_cublasLtDisabled=true: the calling thread set the
  //              mode explicitly (setCublasWorkspaceForCapture/Warmup); do
  //              not overwrite it here.
  //   TF32/DEFAULT — normal lazy TF32 policy (sm_80+, env-gated).
  // The applied mode is tracked per thread handle (tl.appliedMode), not per device:
  // retiring a handle on a device switch (above) resets it, so the next acquisition
  // on this thread re-applies the policy mode rather than trusting a stale value left
  // over from whichever thread previously owned the pooled handle.
  constexpr int MODE_DEFAULT = 0, MODE_TF32 = 1, MODE_PEDANTIC = 2;
  bool wantTf32 = sd::Environment::getInstance().cublasTf32Enabled();
  if (tl.smMajor < 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    tl.smMajor = prop.major;
  }
  if (CublasHelper::inDeterministicWindow()) {
    if (tl.appliedMode != MODE_PEDANTIC) {
      // ZLUDA has no PEDANTIC math mode (ZludaRuntime.h's supportsCublasPedanticMathMode: the
      // FromCuda translation has only DEFAULT and TF32 arms), so the set below returns
      // NOT_SUPPORTED there and the handle keeps its previous mode while the window is open. The
      // GEMM stays VENDOR-ordered (ContractionUlpBounds.h nativeContractionOrder) — never assumed
      // deterministic — which is the correctness contract behind this window on that artifact.
      if (!zluda::supportsCublasPedanticMathMode()) {
        DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: ZLUDA declines PEDANTIC (no rocBLAS math-mode "
                 "equivalent); the handle keeps mode=%d while the deterministic window is open",
                 tl.appliedMode);
      }
      cublasSetMathMode(*tl.handle, zluda::cublasHandleMathMode(CUBLAS_PEDANTIC_MATH));
      DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: thread handle %p -> PEDANTIC "
               "(deterministic window open, was mode=%d)",
               (void*)tl.handle, tl.appliedMode);
      tl.appliedMode = MODE_PEDANTIC;
    }
  } else if (!tl_cublasLtDisabled) {
    int want = (wantTf32 && tl.smMajor >= 8) ? MODE_TF32 : MODE_DEFAULT;
    if (want != tl.appliedMode) {
      cublasSetMathMode(*tl.handle, zluda::cublasHandleMathMode(want == MODE_TF32 ? CUBLAS_TF32_TENSOR_OP_MATH
                                                       : CUBLAS_DEFAULT_MATH));
      DSP_DIAG(EXECUTE, "CUBLAS_HANDLE_MODE: thread handle %p -> %s "
               "(window closed, was mode=%d)",
               (void*)tl.handle, want == MODE_TF32 ? "TF32" : "DEFAULT", tl.appliedMode);
      tl.appliedMode = want;
    }
  } else {
    // Caller manages the mode explicitly; forget our tracking so the next
    // unmanaged acquisition re-applies the policy mode.
    tl.appliedMode = -1;
  }

  return reinterpret_cast<void*>(tl.handle);
}

// ── Process-global deterministic-math window ────────────────────────────
// Depth-counted so nested/overlapping plan executions (multi-threaded plan
// sharing) keep the window open until the LAST participant exits.
static std::atomic<int> g_deterministicCublasDepth{0};

void CublasHelper::enterDeterministicWindow() {
  int prev = g_deterministicCublasDepth.fetch_add(1, std::memory_order_relaxed);
  DSP_DIAG(EXECUTE, "CUBLAS_DETERMINISTIC_WINDOW: enter depth=%d -> %d "
           "(handles acquired on ANY thread converge to PEDANTIC)",
           prev, prev + 1);
}
void CublasHelper::exitDeterministicWindow() {
  int prev = g_deterministicCublasDepth.fetch_sub(1, std::memory_order_relaxed);
  DSP_DIAG(EXECUTE, "CUBLAS_DETERMINISTIC_WINDOW: exit depth=%d -> %d%s",
           prev, prev > 0 ? prev - 1 : 0,
           prev <= 0 ? " (UNBALANCED — clamped to 0)" : "");
  if (prev <= 0) {
    // Unbalanced exit — clamp to zero rather than going negative (a negative
    // depth would silently disable PEDANTIC for all future windows).
    g_deterministicCublasDepth.store(0, std::memory_order_relaxed);
  }
}
bool CublasHelper::inDeterministicWindow() {
  // The EXISTING explicit fast-math opt-in wins over the deterministic window:
  // cublasTf32Enabled is a deliberate, documented user choice for TF32 GEMMs
  // (speed over bitwise reproducibility — production decode tolerates the
  // logit drift). Accuracy/parity tests never set it, so they keep PEDANTIC.
  if (sd::Environment::getInstance().cublasTf32Enabled()) return false;
  return g_deterministicCublasDepth.load(std::memory_order_relaxed) > 0;
}

// cuBLAS Lt handle: one per thread/device, recycled like the cuBLAS handle (cublasLtDestroy
// also invalidates captures open on other threads). Returns nullptr if Lt is not available
// (fallback to standard cuBLAS).
void* CublasHelper::ltHandle() {
  // One Lt handle per thread, not per (thread, device), mirroring handle(int) above:
  // switching devices retires the previous device's Lt handle into the process-wide
  // pool rather than destroying it, because cublasLtDestroy synchronizes the device.
  // tl.retire() makes no CUDA call, so it is safe from ThreadCublasLtHandle's
  // destructor during TLS teardown (helpers/cuda/ThreadCudaHandleRetirement.h).
  auto& tl = tl_cublasLt;
  int currentDevice = AffinityManager::currentDeviceId();
  if (currentDevice < 0 || currentDevice >= static_cast<int>(_cache.size())) return nullptr;
  if (tl.handle != nullptr && tl.deviceId == currentDevice) {
    return reinterpret_cast<void*>(&tl.handle);
  }

  // Device changed or not initialized - replace the Lt handle
  tl.retire();
  if (!tl.available) {
    return nullptr;  // Lt not available on this system
  }

  // Lt handles carry no stream or math mode, so a reused one needs no reset.
  cublasLtHandle_t handle = nullptr;
  if (!retiredCublasLtHandles().take(currentDevice, &handle)) {
    if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
      tl.available = false;
      return nullptr;
    }
  }

  tl.handle = handle;
  tl.deviceId = currentDevice;
  return reinterpret_cast<void*>(&tl.handle);
}

void* CublasHelper::ltHandle(int deviceId) {
  // For explicit device request, save and restore current device
  int savedDevice = AffinityManager::currentDeviceId();
  AffinityManager::setCurrentNativeDevice(deviceId);
  void* result = ltHandle();
  AffinityManager::setCurrentNativeDevice(savedDevice);
  return result;
}
}  // namespace sd
