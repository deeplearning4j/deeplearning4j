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
//  @author raver119@gmail.com
//  @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <cublas_v2.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/batched_gemm.h>
#include <ops/specials_cuda.h>
#include <system/op_boilerplate.h>
#include <types/float16.h>

#include <indexing/NDIndexUtils.h>
#include <ops/declarable/CustomOperations.h>

namespace sd {
namespace ops {
namespace helpers {

// Switches a cuBLAS handle's pointer mode for one call and restores the previous mode on scope exit
// (including exceptions). cuBLAS handles are thread-local (CublasHelper), so the switched mode is
// only ever seen by this thread's calls inside the scope. Setting the mode is handle state only —
// no stream work — so it is safe under graph capture.
class CublasPointerModeScope {
 public:
  CublasPointerModeScope(cublasHandle_t handle, cublasPointerMode_t mode) : _handle(handle) {
    cublasStatus_t status = cublasGetPointerMode(_handle, &_saved);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::string msg = "bgemm: cublasGetPointerMode failed; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    status = cublasSetPointerMode(_handle, mode);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::string msg = "bgemm: cublasSetPointerMode failed; Error code: [" + std::to_string(status) + "]";
      THROW_EXCEPTION(msg.c_str());
    }
    _active = true;
  }
  ~CublasPointerModeScope() {
    if (_active) cublasSetPointerMode(_handle, _saved);
  }
  CublasPointerModeScope(const CublasPointerModeScope&) = delete;
  CublasPointerModeScope& operator=(const CublasPointerModeScope&) = delete;

 private:
  cublasHandle_t _handle;
  cublasPointerMode_t _saved = CUBLAS_POINTER_MODE_HOST;
  bool _active = false;
};

// Device-resident alpha/beta for CUBLAS_POINTER_MODE_DEVICE, in the scalar type the GEMM's compute
// type expects: one value shared by every batch entry, or one value per entry (the CPU helper's
// contract). Same dtype: `values` itself (its special buffer starts at element 0). Other dtype: a
// device-side cast; per-entry values that are not a vector: a device-side C-order copy. Empty: a
// scalar holding `fallback`, uploaded by prepareSpecialUse. `step` receives the element distance
// between consecutive entries' values, 0 when one value is shared. Temporaries are appended to `owned`.
static NDArray* deviceGemmScalar(NDArray* values, DataType scalarType, double fallback, LongType batchSize,
                                 const char* name, LaunchContext* context, std::vector<NDArray*>& owned,
                                 LongType& step) {
  step = 0;
  if (values == nullptr || values->lengthOf() == 0) {
    std::vector<LongType> scalarShape = {};
    std::vector<double> scalarValue = {fallback};
    auto* scalar = new NDArray('c', scalarShape, scalarValue, scalarType, context);
    owned.push_back(scalar);
    return scalar;
  }
  const LongType length = values->lengthOf();
  if (length != 1 && length != batchSize) {
    std::string msg = std::string("batched_gemm: ") + name + " must hold one value or one value per batch entry (" +
                      std::to_string(batchSize) + "), got " + std::to_string(length) + " values";
    THROW_EXCEPTION(msg.c_str());
  }
  NDArray* device = values;
  if (values->dataType() != scalarType) {
    device = values->cast(scalarType);
    owned.push_back(device);
  }
  if (length == 1) return device;
  LongType vectorDim = 0;
  if (device->isCommonVector(vectorDim)) {
    step = device->strideAt(vectorDim);
    return device;
  }
  NDArray* dense = device->dup('c');
  owned.push_back(dense);
  step = 1;
  return dense;
}

static inline void reapplyCublasWorkspace(cublasHandle_t handle) {
  // Skip during CUDA graph capture: workspace was pre-set by setCublasWorkspaceForCapture
  // before cudaStreamBeginCapture; calling cublasSetWorkspace on a capturing stream may
  // inject a host-callback node into the graph.
  if (!tl_graphExecutionActive && tl_cublasWorkspacePtr != nullptr && tl_cublasWorkspaceSize > 0) {
    cublasSetWorkspace(handle, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
  }
}


void bgemm(NDArray *a, NDArray *b, NDArray *c,  NDArray *alphas,  NDArray *betas,
                  int transA, int transB, int M, int N, int K, int lda, int ldb, int ldc, NDArray *all) {
  // a caller-supplied index belongs to the caller; only the one created here is deleted
  const bool ownsAllIndex = all == nullptr;
  NDArray *allIndex = ownsAllIndex ? NDIndexUtils::createAll() : all;

  // One A, B and C slice per batch entry, as on CPU: the vector overload indexes all three lists by
  // vA.size(), so nothing else may be mixed into the A list.
  int batchSize = a->sizeAt(0);
  std::vector<NDArray *>inputs;
  std::vector<NDArray *> keyInputs;
  std::vector<NDArray *> outputs;

  create_view createView;

  for(int i = 0; i < batchSize; i++) {
    auto point = NDIndexUtils::createPoint(i);
    auto aSlice = createView.evaluate({a, point, allIndex, allIndex},{},{});
    auto bSlice = createView.evaluate({b, point, allIndex, allIndex},{},{});
    auto outSlice = createView.evaluate({c, point, allIndex, allIndex},{},{});
    // the slices are used after these ResultSets go out of scope, so take them over and delete them below
    aSlice.setNonRemovable();
    bSlice.setNonRemovable();
    outSlice.setNonRemovable();
    inputs.push_back(aSlice.at(0));
    keyInputs.push_back(bSlice.at(0));
    outputs.push_back(outSlice.at(0));
    delete point;  // Clean up created point
  }

  bgemm(inputs,keyInputs,outputs,alphas,betas,transA,transB,M,N,K,lda,ldb,ldc);

  // the slices are views, so deleting them releases no device memory the queued GEMMs still read
  for (auto slice : inputs) delete slice;
  for (auto slice : keyInputs) delete slice;
  for (auto slice : outputs) delete slice;
  if (ownsAllIndex) delete allIndex;
}

//////////////////////////////////////////////////////////////////////////////
// bsxMXK x bSxKxN = bSxMxN
void bgemm( std::vector<NDArray *> &vA,  std::vector<NDArray *> &vB, std::vector<NDArray *> &vC,
           NDArray *alphas,  NDArray *betas, int transA, int transB, int M, int N, int K,  int lda,
           int ldb,  int ldc) {
  const auto bS = vA.size();  // batch size

  std::vector<NDArray*> pA(bS), pB(bS), pC(bS);

  std::vector<NDArray*> toDelete;
  // Deleted on every exit, newest first; on the normal path after the copy-back below, and after
  // registerSpecialUse recorded the GEMM's uses, so device memory is released stream-ordered.
  struct TempsOwner {
    std::vector<NDArray*>& temps;
    ~TempsOwner() {
      for (auto it = temps.rbegin(); it != temps.rend(); ++it) delete *it;
    }
  } toDeleteOwner{toDelete};

  for (int i = 0; i < bS; ++i) {
      pA[i] = vA[i]->dup('f');  // dup() already returns NDArray*
      toDelete.emplace_back(pA[i]);


      pB[i] = vB[i]->dup('f');  // dup() already returns NDArray*
      toDelete.emplace_back(pB[i]);

      pC[i] = vC[i]->dup('f');  // dup() already returns NDArray*
      toDelete.emplace_back(pC[i]);


    if (pC[i]->ordering() != 'f') {
      auto temp = pA[i];
      std::vector<sd::LongType> permute = {1,0};
      pA[i] = pB[i]->permute(permute, false, false);  // permute() already returns NDArray*
      pB[i] = temp->permute(permute, false, false);
      pC[i] = pC[i]->permute(permute, false, false);
      toDelete.push_back(pA[i]);
      toDelete.push_back(pB[i]);
      toDelete.push_back(pC[i]);
      M = pA[i]->sizeAt(0);
      K = pA[i]->sizeAt(1);
      N = pB[i]->sizeAt(1);
    }

    NDArray::prepareSpecialUse({pC[i]}, {pA[i], pB[i]});
  }

  LaunchContext * context = vA[0]->getContext();

  // alpha/beta stay on the device: the GEMM runs in CUBLAS_POINTER_MODE_DEVICE and reads them
  // from device memory on the launch stream, ordered after whatever kernel produced them. The
  // former host read (e<T>(0)) forced a D2H + host wait per call, and under capture would have
  // baked a stale value into the graph. Scalar type = what the compute type expects: double for
  // the all-DOUBLE GEMM, float for every other path (FP32 compute / CUDA_R_32F).
  const auto aType = pA[0]->dataType();
  const auto bType = pB[0]->dataType();
  const auto cType = pC[0]->dataType();
  const bool AB(aType == bType), AC(aType == cType), ABC(AB && AC);
  const DataType scalarType = (ABC && aType == DOUBLE) ? DOUBLE : FLOAT32;
  std::vector<NDArray*> scalarTemps;
  TempsOwner scalarTempsOwner{scalarTemps};
  LongType alphaStep = 0, betaStep = 0;
  NDArray* alphaDevice = deviceGemmScalar(alphas, scalarType, 1.0, static_cast<LongType>(bS), "alpha", context,
                                          scalarTemps, alphaStep);
  NDArray* betaDevice = deviceGemmScalar(betas, scalarType, 0.0, static_cast<LongType>(bS), "beta", context,
                                         scalarTemps, betaStep);
  NDArray::prepareSpecialUse({}, {alphaDevice, betaDevice});

  std::vector<void*> pAbuffs(bS), pBbuffs(bS), pCbuffs(bS);
  for (int i = 0; i < bS; ++i) {
    pAbuffs[i] = pA[i]->specialBuffer();
    pBbuffs[i] = pB[i]->specialBuffer();
    pCbuffs[i] = pC[i]->specialBuffer();
  }

  PointersManager manager(context, "helpers::bgemm cuda");

  const void** aBuffers = reinterpret_cast<const void**>(manager.replicatePointer(pAbuffs.data(), bS * sizeof(void*)));
  const void** bBuffers = reinterpret_cast<const void**>(manager.replicatePointer(pBbuffs.data(), bS * sizeof(void*)));
  void** cBuffers = reinterpret_cast<void**>(manager.replicatePointer(pCbuffs.data(), bS * sizeof(void*)));



  const cublasOperation_t transAblas = transA == 112 ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t transBblas = transB == 112 ? CUBLAS_OP_T : CUBLAS_OP_N;

  if(M < 0) THROW_EXCEPTION("M < 0");
  if(N < 0) THROW_EXCEPTION("N < 0");
  if(K < 0) THROW_EXCEPTION("K < 0");


  std::lock_guard<std::mutex> lock(*LaunchContext::deviceMutex());

  auto handle = reinterpret_cast<cublasHandle_t*>(context->getCublasHandle());
  auto stream = context->getCudaStream();

  // Skip cublasSetStream_v2 during CUDA graph capture (see MmulHelper mmulMxM comment).
  cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
  if (!tl_graphExecutionActive) {
    status = cublasSetStream_v2(*handle, *stream);
    if (status != CUBLAS_STATUS_SUCCESS) { std::string msg = "MmulHelper::mmulMxM cuda set stream failed ! Please double check the passed in handle.; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  }
  reapplyCublasWorkspace(*handle);

  const bool supported = (ABC && (aType == DOUBLE || aType == FLOAT32 || aType == HALF || aType == BFLOAT16)) ||
                         (AB && aType == INT8 && cType == FLOAT32) || (AB && aType == HALF && cType == FLOAT32);
  if (!supported) {
    std::string msg = "batched gemm cuda: unsupported dtype combination aType=";
    msg += std::to_string(static_cast<int>(aType));
    msg += " bType=";
    msg += std::to_string(static_cast<int>(bType));
    msg += " cType=";
    msg += std::to_string(static_cast<int>(cType));
    msg += "; supported: FLOAT32, DOUBLE, HALF, BFLOAT16 (all-same), INT8xINT8->FLOAT32, HALFxHALF->FLOAT32";
    THROW_EXCEPTION(msg.c_str());
  }

  {
    // Device pointer mode only around the GEMM calls; restored on scope exit (also on throw).
    CublasPointerModeScope pointerMode(*handle, CUBLAS_POINTER_MODE_DEVICE);
    const auto* alphaBase = static_cast<const int8_t*>(alphaDevice->specialBuffer());
    const auto* betaBase = static_cast<const int8_t*>(betaDevice->specialBuffer());
    const LongType scalarBytes = DataTypeUtils::sizeOf(scalarType);

    // One batched call over `count` entries starting at `first`, all scaled by the alpha/beta at the
    // given device addresses; the API depends on the data types.
    auto gemmBatch = [&](LongType first, int count, const void* alpha, const void* beta) -> cublasStatus_t {
      const void** aPtrs = aBuffers + first;
      const void** bPtrs = bBuffers + first;
      void** cPtrs = cBuffers + first;
      if (ABC && aType == DOUBLE) {
        return cublasDgemmBatched(*handle, transAblas, transBblas, M, N, K, reinterpret_cast<const double*>(alpha),
                                  (const double**)aPtrs, lda, (const double**)bPtrs, ldb,
                                  reinterpret_cast<const double*>(beta), (double**)cPtrs, ldc, count);
      } else if (ABC && aType == FLOAT32) {
        return cublasSgemmBatched(*handle, transAblas, transBblas, M, N, K, reinterpret_cast<const float*>(alpha),
                                  (const float**)aPtrs, lda, (const float**)bPtrs, ldb,
                                  reinterpret_cast<const float*>(beta), (float**)cPtrs, ldc, count);
      } else if (ABC && aType == HALF) {
        // Use GemmBatchedEx with FP32 accumulation — cublasHgemmBatched accumulates in FP16.
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16F, lda, bPtrs,
                                   CUDA_R_16F, ldb, beta, cPtrs, CUDA_R_16F, ldc, count, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      } else if (AB && aType == INT8 && cType == FLOAT32) {
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_8I, lda, bPtrs,
                                   CUDA_R_8I, ldb, beta, cPtrs, CUDA_R_32F, ldc, count, CUDA_R_32F,
                                   CUBLAS_GEMM_DEFAULT);
      } else if (AB && aType == HALF && cType == FLOAT32) {
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16F, lda, bPtrs,
                                   CUDA_R_16F, ldb, beta, cPtrs, CUDA_R_32F, ldc, count, CUDA_R_32F,
                                   CUBLAS_GEMM_DEFAULT);
      }
      // ABC && aType == BFLOAT16
      return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16BF, lda, bPtrs,
                                 CUDA_R_16BF, ldb, beta, cPtrs, CUDA_R_16BF, ldc, count, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT);
    };

    if (alphaStep == 0 && betaStep == 0) {
      status = gemmBatch(0, static_cast<int>(bS), alphaBase, betaBase);
    } else {
      // Per-entry alpha/beta: a cuBLAS batched call shares one alpha and one beta, so each entry is
      // its own call reading its values from device memory (no host read, capture-safe).
      for (LongType i = 0; i < static_cast<LongType>(bS) && status == CUBLAS_STATUS_SUCCESS; ++i)
        status = gemmBatch(i, 1, alphaBase + i * alphaStep * scalarBytes, betaBase + i * betaStep * scalarBytes);
    }
  }

  // The GEMM is enqueued: record its device uses (stream-ordered lifetime of every buffer it reads
  // or writes, including the alpha/beta scalars and their temporaries).
  for (int i = 0; i < bS; ++i) NDArray::registerSpecialUse({pC[i]}, {pA[i], pB[i]});
  NDArray::registerSpecialUse({}, {alphaDevice, betaDevice});

  if (status != CUBLAS_STATUS_SUCCESS) {
    { std::string msg = "MmulHelper::mmulMxM cuda execution failed !; Error code: [" + std::to_string(status) + "]"; THROW_EXCEPTION(msg.c_str()); }
  }

  // No host sync: the copy-back assign below runs on the same stream after the batched GEMM,
  // the device pointer tables are freed stream-ordered by `manager`, and the dup'd temporaries
  // in toDelete are freed GPU-ordered after their recorded uses. Non-blocking error check only.
  DebugHelper::checkErrorCode(stream, "bgemm cuBLAS batched gemm failed");

  for (int i = 0; i < bS; ++i)
    vC[i]->assign(pC[i]);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
