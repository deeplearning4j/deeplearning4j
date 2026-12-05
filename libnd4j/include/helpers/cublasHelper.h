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

#ifndef DEV_TESTS_CUBLASHELPER_H
#define DEV_TESTS_CUBLASHELPER_H

#include <system/common.h>

#include <mutex>
#include <vector>

namespace sd {
class SD_LIB_EXPORT CublasHelper {
 private:
  static std::mutex _mutex;

  std::vector<void*> _cache;
  std::vector<void*> _solvers;
  std::vector<void*> _cudnn;
  std::vector<void*> _sparse;

  CublasHelper();

 public:
  ~CublasHelper();
  static CublasHelper& getInstance();

  void* cudnn();
  void* solver();
  void* sparseHandle();
  void* sparseHandle(int deviceId);

  // ADR-0159 B6 item (B): thread-local cuDNN / cuSOLVER handles, exactly the cuBLAS policy
  // (handle(int) below) and the reason it exists -- cudnn()/solver() above return ONE handle per
  // DEVICE shared by every thread that touches it, so two threads running concurrent cuDNN/cuSOLVER
  // ops on the same device race on which stream is bound at the moment work is enqueued (the same
  // hazard cuBLAS's own handle() comment describes). cudnnThreadLocal/solverThreadLocal give each
  // thread its own handle per device, retired (not destroyed) on thread exit or device switch via
  // the same RetiredHandles<H> pool cuBLAS uses, so setStream+enqueue never needs a lock and a
  // graph capture open on one thread is never touched by another thread's handle traffic.
  // cudnn()/solver() and their backing _cudnn/_solvers arrays are left exactly as they were
  // (cudnn() has no external contract pinning its shape; solver() is pinned verbatim by
  // CublasLazySolverContractTest.cmake's literal-text checks) -- this is a new, additive path, not
  // a replacement of the old one.
  void* cudnnThreadLocal(int deviceId);
  void* solverThreadLocal(int deviceId);

  void* handle();
  void* handle(int deviceId);
  // The calling thread's cuBLAS handle on the CURRENT device if this thread already holds one,
  // else nullptr. Never creates or recycles a handle: cublasCreate allocates device memory outside
  // the memory pool, so state setup/restore for a device that runs no GEMM must not create one.
  void* existingHandle();

  // Apply or remove TF32 math mode on all cached cuBLAS handles.
  // Call after setCublasTf32Enabled() to update existing handles.
  void applyTf32Mode(bool enable);

  // ── Process-global deterministic-math window ──────────────────────────
  // cuBLAS handles are THREAD-LOCAL, so a math mode set by the plan-execution
  // thread never reaches GEMMs dispatched from other threads (ordered-range
  // executors, pool threads). While the window is open (depth > 0), handle()
  // applies CUBLAS_PEDANTIC_MATH to WHICHEVER thread's handle is acquired,
  // and lazily converges back to TF32/DEFAULT after it closes. Depth-counted
  // and exception-balanced by the callers (plan begin/end pairs).
  static void enterDeterministicWindow();
  static void exitDeterministicWindow();
  static bool inDeterministicWindow();

  // cuBLAS Lt (Library) API for optimized GEMM
  // Thread-local, created on-demand per device
  void* ltHandle();
  void* ltHandle(int deviceId);
};
}  // namespace sd

#endif  // DEV_TESTS_CUBLASHELPER_H
