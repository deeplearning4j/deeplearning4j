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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <helpers/ShapeUtils.h>
#include <helpers/svd.h>
#include <system/op_boilerplate.h>

#include <limits>


namespace sd {
namespace ops {
namespace helpers {

#if defined(HAVE_ZLUDA)
void svd(LaunchContext* context, NDArray* x, const std::vector<NDArray*>& outArrs, const bool fullUV,
         const bool calcUV, const int switchNum) {
  THROW_EXCEPTION("SVD requires cuSolver and is not supported by the ZLUDA backend");
}
#else

// cuSolver destroys A even when no singular vectors are requested. Layout compatibility
// never permits borrowing a read-only op input as solver workspace.
static NDArray* solverInputCopy(NDArray* input, const char order, std::vector<NDArray*>& owned) {
  NDArray* work = input->dup(order);
  owned.push_back(work);
  return work;
}

// gesvdj's convergence tolerance, set by the translation to its tightest: the machine accuracy of the work type, which
// is also cuSOLVER's own default (cusolverDnXgesvdjSetTolerance). Native's one-sided Jacobi converges to ~2 eps, so a
// looser tolerance (the former 1e-12 for DOUBLE) leaves the vendor result further from native than the library needs to
// be. The sweep cap is cuSOLVER's default too, so convergence, not the cap, ends the iteration.
static double solverTolerance(const DataType dtype) {
  return dtype == DOUBLE ? std::numeric_limits<double>::epsilon()
                         : static_cast<double>(std::numeric_limits<float>::epsilon());
}

static constexpr int kGesvdjMaxSweeps = 100;

//////////////////////////////////////////////////////////////////////////
static void svdQR(LaunchContext* context, NDArray* A, NDArray* S, NDArray* U, NDArray* VT, const bool fullUV,
                  const bool calcUV) {
  // since cusa api cusolverDnDgesvd/cusolverDnSgesvd have following constrain on input matrix A: A_rows >= A_columns &&
  // A_order = 'f' we make this function to have deal with 2 valid cases only: 1) A_rows >= A_columns and A_corder = 'f'
  // 2) A_rows <= A_columns and A_corder = 'c'    - int this case perform transposition to get f order
  // if 1) or 2) are not met then throw exception

  // A  [m, n]
  // S  [n]
  // U  [m, m] or [m, n] if fullUV = false and m > n
  // VT [n, n] or [m, n] if fullUV = false and m < n

  if (A->rankOf() != 2) THROW_EXCEPTION("svdQR: rank of A array is not equal 2 !");

  LongType m = A->sizeAt(0);
  LongType n = A->sizeAt(1);
  const LongType minDim = m < n ? m : n;
  const char orderA = A->ordering();

  if (m < n) THROW_EXCEPTION("svdQR: due to cuda api input constrains given shape of A array are not valid !");

  // Check S shape - should be [minDim]
  if (S->rankOf() != 1 || S->sizeAt(0) != minDim)
    THROW_EXCEPTION("svdQR: wrong shape of S array !");

  if (calcUV) {
    // U should be [m, m] if fullUV, otherwise [m, minDim]
    if (U->rankOf() != 2) {
      THROW_EXCEPTION("svdQR: wrong shape of U array !");
    }
    if (fullUV && (U->sizeAt(0) != m || U->sizeAt(1) != m)) {
      THROW_EXCEPTION("svdQR: wrong shape of U array !");
    } else if (!fullUV && (U->sizeAt(0) != m || U->sizeAt(1) != minDim)) {
      THROW_EXCEPTION("svdQR: wrong shape of U array !");
    }

    // VT should be [n, n] if fullUV, otherwise [minDim, n]
    if (VT->rankOf() != 2) {
      THROW_EXCEPTION("svdQR: wrong shape of VT array !");
    }
    if (fullUV && (VT->sizeAt(0) != n || VT->sizeAt(1) != n)) {
      THROW_EXCEPTION("svdQR: wrong shape of VT array !");
    }
    else if (!fullUV && (VT->sizeAt(0) != minDim || VT->sizeAt(1) != n)) {
      THROW_EXCEPTION("svdQR: wrong shape of VT array !");
    }
  }

  NDArray* pA = nullptr;
  NDArray* pS = S;
  NDArray* pU = U;
  NDArray* pVT = VT;

  std::vector<NDArray*> toDelete;

  pA = solverInputCopy(A, 'f', toDelete);

    pS =S->dup('f');
    toDelete.push_back(pS);


  if (calcUV) {
    if (pU->ordering() == 'c') {
      pU =U->dup('f');
      toDelete.push_back(pU);
    }

    if (pVT->ordering() == 'c') {
      pVT = VT->dup('f');
      toDelete.push_back(pVT);
    }
  }

  // ADR-0159 B6 item (B): no deviceMutex() lock here -- getCusolverHandle() now returns a
  // thread-local cusolverDnHandle_t (CublasHelper::solverThreadLocal), never shared across
  // threads, so setStream+enqueue on it cannot race the way a per-device shared handle could.

  // create cusolverDn handle
  cusolverDnHandle_t* handle = (cusolverDnHandle_t*)context->getCusolverHandle();  // nullptr;
  if (handle == nullptr) THROW_EXCEPTION("svdQR: cuda failed !; Error code: [-1]");

  // stream
  auto status = cusolverDnSetStream(*handle, *context->getCudaStream());
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdQR: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // query working space of SVD
  int lwork = 0;
  if (A->dataType() == DOUBLE)
    status = cusolverDnDgesvd_bufferSize(*handle, m, n, &lwork);
  else if (A->dataType() == FLOAT32)
    status = cusolverDnSgesvd_bufferSize(*handle, m, n, &lwork);
  else
    THROW_EXCEPTION("svdQR: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdQR: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // Solver workspace and info word: launch-stream temporaries, freed stream-ordered at scope exit.
  PointersManager manager(context, "svdQR");
  void* dWork = manager.allocateDevMem(A->sizeOfT() * lwork);
  if (dWork == nullptr) THROW_EXCEPTION("svdQR: Cannot allocate memory for dWork");

  signed char jobu, jobvt;

  if (calcUV) {
    if (fullUV)
      jobu = jobvt = 'A';
    else
      jobu = jobvt = 'S';
  } else {
    jobu = jobvt = 'N';
  }

  int* devInfo = reinterpret_cast<int*>(manager.allocateDevMem(sizeof(int)));
  if (devInfo == nullptr) THROW_EXCEPTION("svdQR: Cannot allocate memory for devInfo");
  void* rWork = nullptr;

  int lda(m), ldu, ldvt;

  if (calcUV) {
    ldu = pU->sizeAt(0);
    ldvt = pVT->sizeAt(0);
  }

  NDArray::prepareSpecialUse({pA, pS, pU, pVT}, {pA});

  // choose appropriate cuda gemm api depending on data types
  if (A->dataType() == DOUBLE) {
    status = cusolverDnDgesvd(*handle, jobu, jobvt, m, n, reinterpret_cast<double*>(pA->specialBuffer()), lda,
                              reinterpret_cast<double*>(pS->specialBuffer()),
                              calcUV ? reinterpret_cast<double*>(pU->specialBuffer()) : nullptr, ldu,
                              calcUV ? reinterpret_cast<double*>(pVT->specialBuffer()) : nullptr, ldvt,
                              reinterpret_cast<double*>(dWork), lwork, reinterpret_cast<double*>(rWork), devInfo);
  } else if (A->dataType() == FLOAT32) {
    status = cusolverDnSgesvd(*handle, jobu, jobvt, m, n, reinterpret_cast<float*>(pA->specialBuffer()), lda,
                              reinterpret_cast<float*>(pS->specialBuffer()),
                              calcUV ? reinterpret_cast<float*>(pU->specialBuffer()) : nullptr, ldu,
                              calcUV ? reinterpret_cast<float*>(pVT->specialBuffer()) : nullptr, ldvt,
                              reinterpret_cast<float*>(dWork), lwork, reinterpret_cast<float*>(rWork), devInfo);
  } else
    THROW_EXCEPTION("svdQR: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdQR: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  NDArray::registerSpecialUse({pA, pS, pU, pVT}, {pA});

  S->assign(pS);

  if (calcUV) {
    U->assign(pU);
    VT->assign(pVT);
  }

  // The f-order copies' device frees are ordered after the solver and the assigns above
  // (DataBuffer free ordering); dWork/devInfo are freed stream-ordered by the manager.
  for (int i = toDelete.size() - 1; i >= 0; --i) delete toDelete[i];
}

//////////////////////////////////////////////////////////////////////////
static void svdJcb(LaunchContext* context, NDArray* A, NDArray* S, NDArray* U, NDArray* V, const bool fullUV,
                   const bool calcUV) {
  // A [m, n]
  // S [n]
  // U [m, m] or [m, n] if fullUV = false and m > n
  // V [n, n] or [n, m] if fullUV = false and m < n

  if (A->rankOf() != 2) THROW_EXCEPTION("svdJcb: rank of A array is not equal 2 !");

  LongType m = A->sizeAt(0);
  LongType n = A->sizeAt(1);
  const LongType minDim = m < n ? m : n;

  // Check S shape - should be [minDim]
  if (S->rankOf() != 1 || S->sizeAt(0) != minDim) {
    THROW_EXCEPTION("svdJcb: wrong shape of S array !");
  }

  if (U != nullptr) {
    // U should be [m, m] if fullUV, otherwise [m, minDim]
    if (U->rankOf() != 2) {
      THROW_EXCEPTION("svdJcb: wrong shape of U array !");
    }
    if (fullUV && (U->sizeAt(0) != m || U->sizeAt(1) != m)) {
      THROW_EXCEPTION("svdJcb: wrong shape of U array !");
    } else if (!fullUV && (U->sizeAt(0) != m || U->sizeAt(1) != minDim)) {
      THROW_EXCEPTION("svdJcb: wrong shape of U array !");
    }
  }
  if (V != nullptr) {
    // V should be [n, n] if fullUV, otherwise [n, minDim]
    if (V->rankOf() != 2) {
      THROW_EXCEPTION("svdJcb: wrong shape of V array !");
    }
    if (fullUV && (V->sizeAt(0) != n || V->sizeAt(1) != n)) {
      THROW_EXCEPTION("svdJcb: wrong shape of V array !");
    } else if (!fullUV && (V->sizeAt(0) != n || V->sizeAt(1) != minDim)) {
      THROW_EXCEPTION("svdJcb: wrong shape of V array !");
    }
  }

  NDArray* pA = nullptr;

  const bool aForder = m == 1 || A->strideAt(0) == 1;
  const bool aCorder = n == 1 || A->strideAt(1) == 1;

  const bool transA = !aForder && aCorder;

  std::vector<NDArray*> toDelete;
  // gesvdj overwrites the matrix it decomposes, so it works on a copy. A dense C-order copy is
  // interpreted as column-major A^T when transA is set.
  pA = solverInputCopy(A, transA ? 'c' : 'f', toDelete);

  NDArray* pS = S;

    pS = S->dup('f');
    toDelete.push_back(pS);


  NDArray *pU(nullptr), *pV(nullptr);

  int lda = transA ? pA->strideAt(0) : pA->strideAt(1);
  int ldu(transA ? n : m), ldv(transA ? m : n);
  bool uForder(true), vForder(true);


  if (calcUV) {
    pU = transA ? V : U;
    pV = transA ? U : V;

    uForder = pU->sizeAt(0) == 1 || pU->strideAt(0) == 1;
    vForder = pV->sizeAt(0) == 1 || pV->strideAt(0) == 1;

    if (!uForder) {
      pU = pU->dup('f');
      toDelete.push_back(pU);
    }

    if (!vForder) {
      pV = pV->dup('f');
      toDelete.push_back(pV);
    }

    ldu = pU->strideAt(1);
    ldv = pV->strideAt(1);
  }

  // ADR-0159 B6 item (B): no lock here -- see the matching comment in svdQR above.

  // create cusolverDn handle
  cusolverDnHandle_t* handle = (cusolverDnHandle_t*)context->getCusolverHandle();
  if (handle == nullptr) THROW_EXCEPTION("svdJcb: cuda failed !; Error code: [-1]");

  // stream
  auto status = cusolverDnSetStream(*handle, *context->getCudaStream());
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // set parameters
  gesvdjInfo_t gesvdjParams = nullptr;
  status = cusolverDnCreateGesvdjInfo(&gesvdjParams);
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  status = cusolverDnXgesvdjSetTolerance(gesvdjParams, solverTolerance(A->dataType()));
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  status = cusolverDnXgesvdjSetMaxSweeps(gesvdjParams, kGesvdjMaxSweeps);
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // Solver workspace and info word: launch-stream temporaries, freed stream-ordered at scope exit.
  PointersManager manager(context, "svdJcb");
  int* devInfo = reinterpret_cast<int*>(manager.allocateDevMem(sizeof(int)));
  if (devInfo == nullptr) THROW_EXCEPTION("svdJcb: Cannot allocate memory for devInfo");
  const cusolverEigMode_t jobz = calcUV ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  const int econ = !fullUV;

  if (transA) math::sd_swap<LongType>(m, n);

  // *** avoid bug in cuda API ***
  void* nullPtr = nullptr;
  NDArray* arrToAvoidBugInAPI = nullptr;
  if (!calcUV && m != n) {
    int maxDim = m > n ? m : n;
    std::vector<LongType> shape = {maxDim, maxDim};
    arrToAvoidBugInAPI = new NDArray('c', shape, pA->dataType(), context);
    nullPtr = arrToAvoidBugInAPI->specialBuffer();
  }
  // ******************

  NDArray::prepareSpecialUse({pA, pS, pU, pV}, {pA});

  // query working space of SVD
  int lwork = 0;
  if (A->dataType() == DOUBLE)
    status = cusolverDnDgesvdj_bufferSize(
        *handle, jobz, econ, m, n, reinterpret_cast<double*>(pA->specialBuffer()), lda,
        reinterpret_cast<double*>(pS->specialBuffer()),
        calcUV ? reinterpret_cast<double*>(pU->specialBuffer()) : reinterpret_cast<double*>(nullPtr), ldu,
        calcUV ? reinterpret_cast<double*>(pV->specialBuffer()) : reinterpret_cast<double*>(nullPtr), ldv, &lwork,
        gesvdjParams);
  else if (A->dataType() == FLOAT32)
    status = cusolverDnSgesvdj_bufferSize(
        *handle, jobz, econ, m, n, reinterpret_cast<float*>(pA->specialBuffer()), lda,
        reinterpret_cast<float*>(pS->specialBuffer()),
        calcUV ? reinterpret_cast<float*>(pU->specialBuffer()) : reinterpret_cast<float*>(nullPtr), ldu,
        calcUV ? reinterpret_cast<float*>(pV->specialBuffer()) : reinterpret_cast<float*>(nullPtr), ldv, &lwork,
        gesvdjParams);
  else
    THROW_EXCEPTION("svdJcb: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // allocate memory dWork
  void* dWork = manager.allocateDevMem(A->sizeOfT() * lwork);
  if (dWork == nullptr) THROW_EXCEPTION("svdJcb: Cannot allocate memory for dWork");

  // choose appropriate cuda gemm api depending on data types
  if (A->dataType() == DOUBLE) {
    status = cusolverDnDgesvdj(
        *handle, jobz, econ, m, n, reinterpret_cast<double*>(pA->specialBuffer()), lda,
        reinterpret_cast<double*>(pS->specialBuffer()),
        calcUV ? reinterpret_cast<double*>(pU->specialBuffer()) : reinterpret_cast<double*>(nullPtr), ldu,
        calcUV ? reinterpret_cast<double*>(pV->specialBuffer()) : reinterpret_cast<double*>(nullPtr), ldv,
        reinterpret_cast<double*>(dWork), lwork, devInfo, gesvdjParams);
  } else if (A->dataType() == FLOAT32) {
    status = cusolverDnSgesvdj(
        *handle, jobz, econ, m, n, reinterpret_cast<float*>(pA->specialBuffer()), lda,
        reinterpret_cast<float*>(pS->specialBuffer()),
        calcUV ? reinterpret_cast<float*>(pU->specialBuffer()) : reinterpret_cast<float*>(nullPtr), ldu,
        calcUV ? reinterpret_cast<float*>(pV->specialBuffer()) : reinterpret_cast<float*>(nullPtr), ldv,
        reinterpret_cast<float*>(dWork), lwork, devInfo, gesvdjParams);
  } else
    THROW_EXCEPTION("svdJcb: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdJcb: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  NDArray::registerSpecialUse({pA, pS, pU, pV}, {pA});

   S->assign(pS);

  if (calcUV) {
    NDArray* resultU = transA ? pV : pU;
    NDArray* resultV = transA ? pU : pV;
    if (resultU != U) U->assign(resultU);
    if (resultV != V) V->assign(resultV);
  }

  if (!calcUV && m != n) delete arrToAvoidBugInAPI;

  for (int i = toDelete.size() - 1; i >= 0; --i) delete toDelete[i];

  // dWork/devInfo are freed stream-ordered by the manager at scope exit; the gesvdj info
  // object is host-side parameter state only.
  if (gesvdjParams) cusolverDnDestroyGesvdjInfo(gesvdjParams);
}

//////////////////////////////////////////////////////////////////////////
static void svdBatched(LaunchContext* context, NDArray* A, NDArray* S, NDArray* U, NDArray* V,
                       const bool fullUV, const bool calcUV) {
  // A [..., m, n]
  // S [..., n]
  // U [..., m, m] or [..., m, n] if fullUV = false and m > n
  // V [..., n, n] or [..., n, m] if fullUV = false and m < n

  auto m = A->sizeAt(-2);
  auto n = A->sizeAt(-1);
  const int minDim = m < n ? m : n;
  const LongType bS = A->lengthOf() / (m * n);

  if (m > 32 || n > 32) THROW_EXCEPTION("svdBatched: numbers of rows and columns should be <= 32 !");

  if (minDim != S->sizeAt(-1)) THROW_EXCEPTION("svdBatched: wrong shape of S array !");

  if (calcUV) {
    if (U->sizeAt(-2) != m) THROW_EXCEPTION("svdBatched: wrong shape of U array !");
    if (U->sizeAt(-1) != (fullUV ? m : minDim)) THROW_EXCEPTION("svdBatched: wrong shape of U array !");
    if (U->lengthOf() / (U->sizeAt(-2) * U->sizeAt(-1)) != bS)
      THROW_EXCEPTION("svdBatched: wrong shape of U array !");

    if (V->sizeAt(-2) != n) THROW_EXCEPTION("svdBatched: wrong shape of V array !");
    if (V->sizeAt(-1) != (fullUV ? n : minDim)) THROW_EXCEPTION("svdBatched: wrong shape of V array !");
    if (V->lengthOf() / (V->sizeAt(-2) * V->sizeAt(-1)) != bS)
      THROW_EXCEPTION("svdBatched: wrong shape of V array !");
  }

  NDArray* pA = nullptr;
  NDArray* pS = S;
  NDArray* pU = U;
  NDArray* pV = V;

  std::vector<NDArray*> toDelete;

  pA = solverInputCopy(A, 'f', toDelete);

    pS = S->dup('f');
    toDelete.push_back(pS);


  if (calcUV) {
    if (pU->ordering() == 'c') {
      pU = U->dup('f');
      toDelete.push_back(pU);
    }

    if (pV->ordering() == 'c') {
      pV = V->dup('f');  // dup() already returns NDArray*
      toDelete.push_back(pV);
    }
  }

  // Use the launch context's cusolverDn handle (bound to the context's device): a per-call
  // cusolverDnCreate/cusolverDnDestroy pair is a device-wide implicit synchronization and is
  // not legal under stream capture. ADR-0159 B6 item (B): no deviceMutex() lock -- the handle is
  // thread-local (CublasHelper::solverThreadLocal), never shared across threads.
  cusolverDnHandle_t* handlePtr = (cusolverDnHandle_t*)context->getCusolverHandle();
  if (handlePtr == nullptr) THROW_EXCEPTION("svdBatched: cuda failed !; Error code: [-1]");
  cusolverDnHandle_t handle = *handlePtr;

  // stream
  cusolverStatus_t status = cusolverDnSetStream(handle, *context->getCudaStream());
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // set parameters
  gesvdjInfo_t gesvdjParams = nullptr;
  status = cusolverDnCreateGesvdjInfo(&gesvdjParams);
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  status = cusolverDnXgesvdjSetTolerance(gesvdjParams, solverTolerance(A->dataType()));
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  status = cusolverDnXgesvdjSetMaxSweeps(gesvdjParams, kGesvdjMaxSweeps);
  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // devInfo: one info word per batch entry; launch-stream temporary freed stream-ordered at scope exit.
  PointersManager manager(context, "svdBatched");
  int* devInfo = reinterpret_cast<int*>(manager.allocateDevMem(sizeof(LongType) * bS));
  if (devInfo == nullptr) THROW_EXCEPTION("svdBatched: Cannot allocate memory for devInfo");

  const cusolverEigMode_t jobz = calcUV ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;

  int lda(m), ldu, ldv;

  if (calcUV) {
    ldu = pU->sizeAt(-2);
    ldv = pV->sizeAt(-2);
  }

  // Ak (i,j) = A[i + 5*j + 25*k]

  // query working space of SVD
  int lwork = 0;
  if (A->dataType() == DOUBLE)
    status = cusolverDnDgesvdjBatched_bufferSize(handle, jobz, m, n, reinterpret_cast<double*>(pA->specialBuffer()),
                                                 lda, reinterpret_cast<double*>(pS->specialBuffer()),
                                                 calcUV ? reinterpret_cast<double*>(pU->specialBuffer()) : nullptr, ldu,
                                                 calcUV ? reinterpret_cast<double*>(pV->specialBuffer()) : nullptr, ldv,
                                                 &lwork, gesvdjParams, bS);
  else if (A->dataType() == FLOAT32)
    status = cusolverDnSgesvdjBatched_bufferSize(
        handle, jobz, m, n, reinterpret_cast<float*>(pA->specialBuffer()), lda,
        reinterpret_cast<float*>(pS->specialBuffer()), calcUV ? reinterpret_cast<float*>(pU->specialBuffer()) : nullptr,
        ldu, calcUV ? reinterpret_cast<float*>(pV->specialBuffer()) : nullptr, ldv, &lwork, gesvdjParams, bS);
  else
    THROW_EXCEPTION("svdBatched: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  // allocate memory dWork
  void* dWork = manager.allocateDevMem(A->sizeOfT() * lwork);
  if (dWork == nullptr) THROW_EXCEPTION("svdBatched: Cannot allocate memory for dWork");

  NDArray::prepareSpecialUse({pA, pS, pU, pV}, {pA});

  // choose appropriate cuda gemm api depending on data types
  if (A->dataType() == DOUBLE) {
    status = cusolverDnDgesvdjBatched(handle, jobz, m, n, reinterpret_cast<double*>(pA->specialBuffer()), lda,
                                      reinterpret_cast<double*>(pS->specialBuffer()),
                                      calcUV ? reinterpret_cast<double*>(pU->specialBuffer()) : nullptr, ldu,
                                      calcUV ? reinterpret_cast<double*>(pV->specialBuffer()) : nullptr, ldv,
                                      reinterpret_cast<double*>(dWork), lwork, devInfo, gesvdjParams, bS);
  } else if (A->dataType() == FLOAT32) {
    status = cusolverDnSgesvdjBatched(handle, jobz, m, n, reinterpret_cast<float*>(pA->specialBuffer()), lda,
                                      reinterpret_cast<float*>(pS->specialBuffer()),
                                      calcUV ? reinterpret_cast<float*>(pU->specialBuffer()) : nullptr, ldu,
                                      calcUV ? reinterpret_cast<float*>(pV->specialBuffer()) : nullptr, ldv,
                                      reinterpret_cast<float*>(dWork), lwork, devInfo, gesvdjParams, bS);
  } else
    THROW_EXCEPTION("svdBatched: given data type is unsupported !");

  if (status != CUSOLVER_STATUS_SUCCESS) { std::string msg = "svdBatched: cuda failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }

  NDArray::registerSpecialUse({pA, pS, pU, pV}, {pA});

  S->assign(pS);

  if (calcUV) {
    U->assign(pU);
    V->assign(pV);
  }

  for (int i = toDelete.size() - 1; i >= 0; --i) delete toDelete[i];

  // dWork/devInfo are freed stream-ordered by the manager at scope exit; the handle is owned
  // by the launch context.
  if (gesvdjParams) cusolverDnDestroyGesvdjInfo(gesvdjParams);
}

////////////////////////////////////////////////////////////////////
void svd(LaunchContext* context, NDArray* x, const std::vector<NDArray*>& outArrs, const bool fullUV,
         const bool calcUV, const int switchNum) {
  NDArray* S = outArrs[0];
  NDArray* U = outArrs[1];
  NDArray* V = outArrs[2];

  // cuSolver gesvdj supports FLOAT32 and DOUBLE directly; promote narrow float types
  // (e.g. HALF, BFLOAT16) to FLOAT32 work buffers and narrow results back on device.
  if (x->dataType() != FLOAT32 && x->dataType() != DOUBLE) {
    NDArray* xWork = x->cast(FLOAT32);
    std::vector<LongType> sShape(S->shapeOf(), S->shapeOf() + S->rankOf());
    NDArray* sWork = new NDArray(S->ordering(), sShape, FLOAT32, context);
    NDArray* uWork = nullptr;
    NDArray* vWork = nullptr;
    if (calcUV && U != nullptr) {
      std::vector<LongType> uShape(U->shapeOf(), U->shapeOf() + U->rankOf());
      uWork = new NDArray(U->ordering(), uShape, FLOAT32, context);
    }
    if (calcUV && V != nullptr) {
      std::vector<LongType> vShape(V->shapeOf(), V->shapeOf() + V->rankOf());
      vWork = new NDArray(V->ordering(), vShape, FLOAT32, context);
    }
    try {
      svd(context, xWork, {sWork, uWork, vWork}, fullUV, calcUV, switchNum);
      S->assign(sWork);
      if (calcUV) {
        if (U != nullptr) U->assign(uWork);
        if (V != nullptr) V->assign(vWork);
      }
    } catch (...) {
      delete xWork;
      delete sWork;
      delete uWork;
      delete vWork;
      throw;
    }
    delete xWork;
    delete sWork;
    delete uWork;
    delete vWork;
    return;
  }

  NDArray::prepareSpecialUse({S, U, V}, {x});

  if (x->rankOf() == 2) {
    svdJcb(context, x, S, U, V, fullUV, calcUV);
  } else {
    ResultSet *tadsU(nullptr), *tadsV(nullptr);

    auto tadsX = x->allTensorsAlongDimension({x->rankOf() - 2, x->rankOf() - 1});
    auto tadsS = S->allTensorsAlongDimension({S->rankOf() - 1});

    if (calcUV) {
      tadsU = new ResultSet(U->allTensorsAlongDimension({U->rankOf() - 2, U->rankOf() - 1}));
      tadsV = new ResultSet(V->allTensorsAlongDimension({V->rankOf() - 2, V->rankOf() - 1}));
    }

    for (int i = 0; i < tadsX.size(); ++i)
      svdJcb(context, tadsX.at(i), tadsS.at(i), calcUV ? tadsU->at(i) : nullptr, calcUV ? tadsV->at(i) : nullptr,
             fullUV, calcUV);

    if (calcUV) {
      delete tadsU;
      delete tadsV;
    }
  }

  NDArray::registerSpecialUse({S, U, V}, {x});
}
#endif

}  // namespace helpers
}  // namespace ops
}  // namespace sd
