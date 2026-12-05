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
#include <algorithm>
#include <type_traits>
#include <helpers/BlasDelegation.h>
#include <helpers/DebugHelper.h>
#include <helpers/PointersManager.h>
#include <ops/declarable/helpers/batched_gemm.h>
#include <ops/specials_cuda.h>
#include <system/op_boilerplate.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <execution/cuda/LaunchDims.h>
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

// ADR-0159 B6 item (C): tl_cublasWorkspacePtr/Size are thread_local, which only rules out two
// threads racing over one cuBLAS HANDLE's workspace setting -- not two threads writing through
// the same underlying BUFFER. That is ruled out separately: tl_cublasWorkspacePtr is only ever
// assigned from one NativeDynamicShapePlan's own cublasWorkspaceBuffer_ (NativeDynamicShapePlan.h)
// by setCublasWorkspaceForWarmup/Capture (NativeDynamicShapePlan_cublas.cu), running on the thread
// executing THAT plan, and no plan instance ever executes on two threads at once: the native plan
// cache key includes threadId (NativePlanCache::Key, graph/NativePlanCache.h) so two threads
// requesting the same graph/shape get two distinct plan objects, and Java's
// DynamicShapePlanExecutor.nativeExecLock serializes every executeNative() call on one executor's
// plan end to end (dispatch through readback). See the matching comment on MmulHelper.cu's
// reapplyCublasWorkspace for the full chain.
static inline void reapplyCublasWorkspace(cublasHandle_t handle) {
  // Skip during CUDA graph capture: workspace was pre-set by setCublasWorkspaceForCapture
  // before cudaStreamBeginCapture; calling cublasSetWorkspace on a capturing stream may
  // inject a host-callback node into the graph.
  if (!tl_graphExecutionActive && tl_cublasWorkspacePtr != nullptr && tl_cublasWorkspaceSize > 0) {
    cublasSetWorkspace(handle, tl_cublasWorkspacePtr, tl_cublasWorkspaceSize);
  }
}

// The epilogue of every cuBLAS call that is handed a caller's alpha. cuBLAS cannot honor the CPU helper's
// bgemmScaledLoop_ contract by itself:
//  - alpha == 0 must give +0 without reading A or B, but in CUBLAS_POINTER_MODE_DEVICE cuBLAS forms
//    0 * (A x B), which is NaN wherever the product is non-finite;
//  - a DOUBLE alpha/beta over FLOAT32/HALF/BFLOAT16 matrices would be narrowed to float before it scales
//    (cuBLAS has no float-data, double-scale GEMM).
// So the GEMM forms each pair's product in a TP temporary (the GEMM's accumulator type: FLOAT32, or DOUBLE for
// DOUBLE matrices) with alpha 1 / beta 0, and this kernel applies alpha and beta in ScaleT = promote(TP, the
// scalars' dtype) -- the CPU helper's and bgemmOwnKernel's rule -- narrowing to TC once, at the store: alpha == 0
// gives +0 without reading the product, and C is read only when beta != 0. `products` are dense column-major
// [rows, cols]; the outputs are read and written through their own strides. alphas/betas are device ScaleT arrays
// (the caller's values themselves when already ScaleT, else a device-side cast, exactly what the plain cuBLAS
// call is handed), one value per entry `step` elements apart (0: one shared value), read on the stream and never
// on the host, so the call stays capture-safe.
template <typename TP, typename TC, typename ScaleT>
static SD_KERNEL void bgemmScaleKernel(const void* const* products, void* const* outputs, const ScaleT* alphas,
                                       LongType alphaStep, const ScaleT* betas, LongType betaStep, LongType rows,
                                       LongType cols, LongType cStrideRow, LongType cStrideCol, LongType batch) {
  const LongType pairLength = rows * cols;
  const LongType total = pairLength * batch;
  const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = first; i < total; i += stride) {
    const LongType pair = i / pairLength;
    const LongType within = i - pair * pairLength;
    const LongType col = within / rows;
    const LongType row = within - col * rows;
    const ScaleT alpha = alphas[pair * alphaStep];
    const ScaleT beta = betas[pair * betaStep];
    ScaleT value = static_cast<ScaleT>(0);
    if (alpha != static_cast<ScaleT>(0))
      value = alpha * static_cast<ScaleT>(reinterpret_cast<const TP*>(products[pair])[row + col * rows]);
    TC* c = reinterpret_cast<TC*>(outputs[pair]) + row * cStrideRow + col * cStrideCol;
    if (beta != static_cast<ScaleT>(0)) value += beta * static_cast<ScaleT>(static_cast<TP>(*c));
    *c = static_cast<TC>(value);
  }
}

// ScaleT = promote(TP, the scalars' dtype), as launchBgemmOwn decides it: DOUBLE products, or DOUBLE scalars over
// narrower matrices (wideScalars), scale in DOUBLE; otherwise in the FLOAT32 accumulator.
template <typename TP, typename TC>
static void launchBgemmScale(LaunchContext* context, void** products, void** outputs, const void* alphas,
                             LongType alphaStep, const void* betas, LongType betaStep, bool wideScalars, LongType rows,
                             LongType cols, LongType cStrideRow, LongType cStrideCol, LongType batch) {
  if (rows <= 0 || cols <= 0 || batch <= 0) return;
  auto stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("pairwiseTransforms");
  if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
    THROW_EXCEPTION("batched_gemm: invalid pairwiseTransforms launch dimensions");
  const auto* productPtrs = reinterpret_cast<const void* const*>(products);
  auto* outputPtrs = reinterpret_cast<void* const*>(outputs);
  // alphas/betas hold ScaleT values: DOUBLE here, the accumulator type TP below (see bgemm's scaleScalarType)
  if (std::is_same<TP, double>::value || wideScalars)
    bgemmScaleKernel<TP, TC, double><<<dims.x, dims.y, 0, *stream>>>(
        productPtrs, outputPtrs, reinterpret_cast<const double*>(alphas), alphaStep,
        reinterpret_cast<const double*>(betas), betaStep, rows, cols, cStrideRow, cStrideCol, batch);
  else
    bgemmScaleKernel<TP, TC, TP><<<dims.x, dims.y, 0, *stream>>>(
        productPtrs, outputPtrs, reinterpret_cast<const TP*>(alphas), alphaStep, reinterpret_cast<const TP*>(betas),
        betaStep, rows, cols, cStrideRow, cStrideCol, batch);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("bgemmScaleKernel failed");
}

// libnd4j's own batched GEMM, the kernel delegation off runs (SD_BLAS_FALLBACK, or a BlasHelper::ThreadDelegationOff
// on the thread: cuBLAS is a vendor GEMM, off exactly as host BLAS is, MmulHelper.cu's mmulMxM). It is the CPU
// helper's bgemmScaledLoop_ contract: a zero-seeded serial fold over K in AccT, alpha and beta applied in ScaleT, one
// narrowing to TC at the store; alpha == 0 reads neither A nor B, beta == 0 does not read C. Operands are the
// column-major pairs with leading dimensions lda/ldb/ldc; alphas/betas are device DOUBLE values `step` apart (0: one
// shared value), read on the stream and never on the host, so the call stays capture-safe.
template <typename TA, typename TC, typename AccT, typename ScaleT>
static SD_KERNEL void bgemmOwnKernel(const void* const* as, const void* const* bs, void* const* cs,
                                     const double* alphas, LongType alphaStep, const double* betas, LongType betaStep,
                                     bool transA, bool transB, int M, int N, int K, int lda, int ldb, int ldc,
                                     LongType batch) {
  const LongType pairLength = static_cast<LongType>(M) * N;
  const LongType total = pairLength * batch;
  const LongType first = static_cast<LongType>(blockIdx.x) * blockDim.x + threadIdx.x;
  const LongType stride = static_cast<LongType>(gridDim.x) * blockDim.x;
  for (LongType i = first; i < total; i += stride) {
    const LongType pair = i / pairLength;
    const LongType within = i - pair * pairLength;
    const LongType n = within / M;
    const LongType m = within - n * M;
    const TA* A = reinterpret_cast<const TA*>(as[pair]);
    const TA* B = reinterpret_cast<const TA*>(bs[pair]);
    TC* c = reinterpret_cast<TC*>(cs[pair]) + m + n * ldc;
    const ScaleT alpha = static_cast<ScaleT>(alphas[pair * alphaStep]);
    const ScaleT beta = static_cast<ScaleT>(betas[pair * betaStep]);
    ScaleT value = static_cast<ScaleT>(0);
    if (alpha != static_cast<ScaleT>(0)) {
      AccT acc = static_cast<AccT>(0);
      for (LongType k = 0; k < K; ++k)
        acc = acc + static_cast<AccT>(A[transA ? (m * lda + k) : (m + k * lda)]) *
                        static_cast<AccT>(B[transB ? (k * ldb + n) : (k + n * ldb)]);
      value = alpha * static_cast<ScaleT>(acc);
    }
    if (beta != static_cast<ScaleT>(0)) value += beta * static_cast<ScaleT>(static_cast<AccT>(*c));
    *c = static_cast<TC>(value);
  }
}

// ScaleT = promote(AccT, the scalars' dtype), as the CPU helper decides it: DOUBLE scalars over narrower matrices
// (wideScalars) scale in DOUBLE.
template <typename TA, typename TC, typename AccT>
static void launchBgemmOwn(LaunchContext* context, const void* const* as, const void* const* bs, void* const* cs,
                           const void* alphas, LongType alphaStep, const void* betas, LongType betaStep,
                           bool wideScalars, bool transA, bool transB, int M, int N, int K, int lda, int ldb, int ldc,
                           LongType batch) {
  if (M <= 0 || N <= 0 || batch <= 0) return;
  auto stream = context->getCudaStream();
  const dim3 dims = getLaunchDims("pairwiseTransforms");
  if (dims.x == 0 || dims.y == 0 || dims.y > 1024)
    THROW_EXCEPTION("batched_gemm: invalid pairwiseTransforms launch dimensions");
  const auto* alphaValues = reinterpret_cast<const double*>(alphas);
  const auto* betaValues = reinterpret_cast<const double*>(betas);
  if (std::is_same<AccT, double>::value || wideScalars)
    bgemmOwnKernel<TA, TC, AccT, double><<<dims.x, dims.y, 0, *stream>>>(
        as, bs, cs, alphaValues, alphaStep, betaValues, betaStep, transA, transB, M, N, K, lda, ldb, ldc, batch);
  else
    bgemmOwnKernel<TA, TC, AccT, AccT><<<dims.x, dims.y, 0, *stream>>>(
        as, bs, cs, alphaValues, alphaStep, betaValues, betaStep, transA, transB, M, N, K, lda, ldb, ldc, batch);
  if (!DebugHelper::streamIsBeingCaptured(stream)) DebugHelper::checkGlobalErrorCode("bgemmOwnKernel failed");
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
  // A DOUBLE alpha/beta over matrices cuBLAS scales in float would be narrowed before it scales (cuBLAS reads
  // float scalars there): those scalars scale in DOUBLE (wideScalars).
  const bool wideScalars = scalarType == FLOAT32 && ((alphas != nullptr && alphas->lengthOf() > 0 && alphas->dataType() == DOUBLE) ||
                                                      (betas != nullptr && betas->lengthOf() > 0 && betas->dataType() == DOUBLE));
  // Any caller alpha goes through bgemmScaleKernel: handed to cuBLAS in device pointer mode, alpha == 0 would
  // still form 0 * (A x B) -- NaN wherever the product is non-finite -- where the contract gives +0 without reading
  // A or B. The GEMM then forms each product in a temporary of its accumulator type with alpha 1 / beta 0, and the
  // kernel applies the caller's alpha/beta. An empty alpha is the BLAS default 1, which cuBLAS applies exactly.
  // Decided from the arrays' dtypes and lengths alone, never from their values: reading a value would be a D2H
  // plus host wait per call, and a value baked at capture would go stale on replay.
  const bool scaledProducts = wideScalars || (alphas != nullptr && alphas->lengthOf() > 0);
  std::vector<NDArray*> scalarTemps;
  TempsOwner scalarTempsOwner{scalarTemps};

  // Delegation off: libnd4j's own kernel (bgemmOwnKernel) over the same dtype combinations cuBLAS serves below.
  if (sd::blasDelegationOff()) {
    LongType ownAlphaStep = 0, ownBetaStep = 0;
    NDArray* ownAlpha = deviceGemmScalar(alphas, DOUBLE, 1.0, static_cast<LongType>(bS), "alpha", context, scalarTemps,
                                         ownAlphaStep);
    NDArray* ownBeta = deviceGemmScalar(betas, DOUBLE, 0.0, static_cast<LongType>(bS), "beta", context, scalarTemps,
                                        ownBetaStep);
    NDArray::prepareSpecialUse({}, {ownAlpha, ownBeta});
    std::vector<void*> aOwn(bS), bOwn(bS), cOwn(bS);
    for (int i = 0; i < bS; ++i) {
      aOwn[i] = pA[i]->specialBuffer();
      bOwn[i] = pB[i]->specialBuffer();
      cOwn[i] = pC[i]->specialBuffer();
    }
    PointersManager ownManager(context, "helpers::bgemm cuda own kernel");
    const auto* as = reinterpret_cast<const void* const*>(ownManager.replicatePointer(aOwn.data(), bS * sizeof(void*)));
    const auto* bs = reinterpret_cast<const void* const*>(ownManager.replicatePointer(bOwn.data(), bS * sizeof(void*)));
    auto* cs = reinterpret_cast<void* const*>(ownManager.replicatePointer(cOwn.data(), bS * sizeof(void*)));
    const void* av = ownAlpha->specialBuffer();
    const void* bv = ownBeta->specialBuffer();
    const bool tA = transA == 112, tB = transB == 112;
    const LongType batch = static_cast<LongType>(bS);
    if (ABC && aType == DOUBLE)
      launchBgemmOwn<double, double, double>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars, tA,
                                             tB, M, N, K, lda, ldb, ldc, batch);
    else if (ABC && aType == FLOAT32)
      launchBgemmOwn<float, float, float>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars, tA, tB,
                                          M, N, K, lda, ldb, ldc, batch);
    else if (ABC && aType == HALF)
      launchBgemmOwn<float16, float16, float>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars, tA,
                                              tB, M, N, K, lda, ldb, ldc, batch);
    else if (ABC && aType == BFLOAT16)
      launchBgemmOwn<bfloat16, bfloat16, float>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars,
                                                tA, tB, M, N, K, lda, ldb, ldc, batch);
    else if (AB && aType == INT8 && cType == FLOAT32)
      launchBgemmOwn<int8_t, float, float>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars, tA, tB,
                                           M, N, K, lda, ldb, ldc, batch);
    else if (AB && aType == HALF && cType == FLOAT32)
      launchBgemmOwn<float16, float, float>(context, as, bs, cs, av, ownAlphaStep, bv, ownBetaStep, wideScalars, tA,
                                            tB, M, N, K, lda, ldb, ldc, batch);
    else {
      std::string msg = "batched gemm cuda: unsupported dtype combination aType=" +
                        std::to_string(static_cast<int>(aType)) + " bType=" + std::to_string(static_cast<int>(bType)) +
                        " cType=" + std::to_string(static_cast<int>(cType)) +
                        "; supported: FLOAT32, DOUBLE, HALF, BFLOAT16 (all-same), INT8xINT8->FLOAT32, HALFxHALF->FLOAT32";
      THROW_EXCEPTION(msg.c_str());
    }
    for (int i = 0; i < bS; ++i) NDArray::registerSpecialUse({pC[i]}, {pA[i], pB[i]});
    NDArray::registerSpecialUse({}, {ownAlpha, ownBeta});
    for (int i = 0; i < bS; ++i) vC[i]->assign(pC[i]);
    return;
  }

  LongType alphaStep = 0, betaStep = 0;
  // what cuBLAS reads: the caller's alpha/beta, or on the scaled-products path the product's own 1 / 0
  NDArray* alphaDevice = deviceGemmScalar(scaledProducts ? nullptr : alphas, scalarType, 1.0, static_cast<LongType>(bS),
                                          "alpha", context, scalarTemps, alphaStep);
  NDArray* betaDevice = deviceGemmScalar(scaledProducts ? nullptr : betas, scalarType, 0.0, static_cast<LongType>(bS),
                                         "beta", context, scalarTemps, betaStep);
  NDArray::prepareSpecialUse({}, {alphaDevice, betaDevice});
  // what bgemmScaleKernel reads: the caller's alpha/beta in ScaleT = promote(accumulator, scalars) -- DOUBLE for
  // DOUBLE matrices or DOUBLE scalars (an exact widening), else the FLOAT32 scalar type the plain cuBLAS call reads,
  // so this path adds no cast the plain call did not already make
  const DataType scaleScalarType = wideScalars ? DOUBLE : scalarType;
  NDArray* scaleAlpha = nullptr;
  NDArray* scaleBeta = nullptr;
  LongType scaleAlphaStep = 0, scaleBetaStep = 0;
  // the GEMM writes this dtype: the output's own, or on the scaled-products path its accumulator type (DOUBLE for
  // DOUBLE matrices, FLOAT32 for every other combination: cuBLAS computes those in 32-bit float)
  const DataType productType = scaledProducts ? scalarType : cType;
  std::vector<NDArray*> products;
  if (scaledProducts) {
    scaleAlpha = deviceGemmScalar(alphas, scaleScalarType, 1.0, static_cast<LongType>(bS), "alpha", context,
                                  scalarTemps, scaleAlphaStep);
    scaleBeta = deviceGemmScalar(betas, scaleScalarType, 0.0, static_cast<LongType>(bS), "beta", context, scalarTemps,
                                 scaleBetaStep);
    NDArray::prepareSpecialUse({}, {scaleAlpha, scaleBeta});
    for (int i = 0; i < bS; ++i) {
      std::vector<LongType> productShape = {pC[i]->sizeAt(0), pC[i]->sizeAt(1)};
      auto* product = new NDArray('f', productShape, productType, context);
      scalarTemps.push_back(product);
      products.push_back(product);
    }
    NDArray::prepareSpecialUse(products, {});
  }

  std::vector<void*> pAbuffs(bS), pBbuffs(bS), pCbuffs(bS), productBuffs(scaledProducts ? bS : 0);
  for (int i = 0; i < bS; ++i) {
    pAbuffs[i] = pA[i]->specialBuffer();
    pBbuffs[i] = pB[i]->specialBuffer();
    pCbuffs[i] = pC[i]->specialBuffer();
    if (scaledProducts) productBuffs[i] = products[i]->specialBuffer();
  }

  PointersManager manager(context, "helpers::bgemm cuda");

  const void** aBuffers = reinterpret_cast<const void**>(manager.replicatePointer(pAbuffs.data(), bS * sizeof(void*)));
  const void** bBuffers = reinterpret_cast<const void**>(manager.replicatePointer(pBbuffs.data(), bS * sizeof(void*)));
  void** cBuffers = reinterpret_cast<void**>(manager.replicatePointer(pCbuffs.data(), bS * sizeof(void*)));
  // the buffers the GEMM writes, and the leading dimension it writes them with
  void** gemmOutBuffers = cBuffers;
  int gemmOutLd = ldc;
  if (scaledProducts) {
    gemmOutBuffers = reinterpret_cast<void**>(manager.replicatePointer(productBuffs.data(), bS * sizeof(void*)));
    gemmOutLd = static_cast<int>(std::max<LongType>(1, products[0]->sizeAt(0)));
  }



  const cublasOperation_t transAblas = transA == 112 ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t transBblas = transB == 112 ? CUBLAS_OP_T : CUBLAS_OP_N;

  if(M < 0) THROW_EXCEPTION("M < 0");
  if(N < 0) THROW_EXCEPTION("N < 0");
  if(K < 0) THROW_EXCEPTION("K < 0");


  // ADR-0159 B6 item (B): no deviceMutex() lock here -- same reasoning as
  // MmulHelper.cu's mmulMxM (cuBLAS handles are thread-local now, so the race
  // a lock would guard no longer exists). No static caches of any kind in
  // this file to re-check for sharing.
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
    // On the widened path the GEMM writes FLOAT32 products (productType) into temporaries, so the API is
    // chosen from the data types and the product type, not the output's.
    const bool productABC = AB && aType == productType;
    auto gemmBatch = [&](LongType first, int count, const void* alpha, const void* beta) -> cublasStatus_t {
      const void** aPtrs = aBuffers + first;
      const void** bPtrs = bBuffers + first;
      void** cPtrs = gemmOutBuffers + first;
      if (productABC && aType == DOUBLE) {
        return cublasDgemmBatched(*handle, transAblas, transBblas, M, N, K, reinterpret_cast<const double*>(alpha),
                                  (const double**)aPtrs, lda, (const double**)bPtrs, ldb,
                                  reinterpret_cast<const double*>(beta), (double**)cPtrs, gemmOutLd, count);
      } else if (productABC && aType == FLOAT32) {
        return cublasSgemmBatched(*handle, transAblas, transBblas, M, N, K, reinterpret_cast<const float*>(alpha),
                                  (const float**)aPtrs, lda, (const float**)bPtrs, ldb,
                                  reinterpret_cast<const float*>(beta), (float**)cPtrs, gemmOutLd, count);
      } else if (productABC && aType == HALF) {
        // Use GemmBatchedEx with FP32 accumulation — cublasHgemmBatched accumulates in FP16.
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16F, lda, bPtrs,
                                   CUDA_R_16F, ldb, beta, cPtrs, CUDA_R_16F, gemmOutLd, count, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      } else if (AB && aType == INT8 && productType == FLOAT32) {
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_8I, lda, bPtrs,
                                   CUDA_R_8I, ldb, beta, cPtrs, CUDA_R_32F, gemmOutLd, count, CUDA_R_32F,
                                   CUBLAS_GEMM_DEFAULT);
      } else if (AB && aType == HALF && productType == FLOAT32) {
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16F, lda, bPtrs,
                                   CUDA_R_16F, ldb, beta, cPtrs, CUDA_R_32F, gemmOutLd, count, CUDA_R_32F,
                                   CUBLAS_GEMM_DEFAULT);
      } else if (AB && aType == BFLOAT16 && productType == FLOAT32) {
        // widened path only: BFLOAT16 matrices, FLOAT32 products
        return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16BF, lda, bPtrs,
                                   CUDA_R_16BF, ldb, beta, cPtrs, CUDA_R_32F, gemmOutLd, count, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT);
      }
      // productABC && aType == BFLOAT16
      return cublasGemmBatchedEx(*handle, transAblas, transBblas, M, N, K, alpha, aPtrs, CUDA_R_16BF, lda, bPtrs,
                                 CUDA_R_16BF, ldb, beta, cPtrs, CUDA_R_16BF, gemmOutLd, count, CUBLAS_COMPUTE_32F,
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

  if (scaledProducts && status == CUBLAS_STATUS_SUCCESS) {
    // C = narrow(alpha * product + beta * C) in ScaleT, on the same stream after the products.
    // Every pair's output was dup('f')'d above, so the pairs share one shape and one set of strides.
    const LongType rows = pC[0]->sizeAt(0), cols = pC[0]->sizeAt(1);
    const LongType cStrideRow = pC[0]->strideAt(0), cStrideCol = pC[0]->strideAt(1);
    const void* scaleAlphas = scaleAlpha->specialBuffer();
    const void* scaleBetas = scaleBeta->specialBuffer();
    const LongType batch = static_cast<LongType>(bS);
    if (productType == DOUBLE && cType == DOUBLE)
      launchBgemmScale<double, double>(context, gemmOutBuffers, cBuffers, scaleAlphas, scaleAlphaStep, scaleBetas,
                                       scaleBetaStep, wideScalars, rows, cols, cStrideRow, cStrideCol, batch);
    else if (productType == FLOAT32 && cType == FLOAT32)
      launchBgemmScale<float, float>(context, gemmOutBuffers, cBuffers, scaleAlphas, scaleAlphaStep, scaleBetas,
                                     scaleBetaStep, wideScalars, rows, cols, cStrideRow, cStrideCol, batch);
    else if (productType == FLOAT32 && cType == HALF)
      launchBgemmScale<float, float16>(context, gemmOutBuffers, cBuffers, scaleAlphas, scaleAlphaStep, scaleBetas,
                                       scaleBetaStep, wideScalars, rows, cols, cStrideRow, cStrideCol, batch);
    else if (productType == FLOAT32 && cType == BFLOAT16)
      launchBgemmScale<float, bfloat16>(context, gemmOutBuffers, cBuffers, scaleAlphas, scaleAlphaStep, scaleBetas,
                                        scaleBetaStep, wideScalars, rows, cols, cStrideRow, cStrideCol, batch);
    else {
      std::string msg = "batched gemm cuda: no scaling epilogue for product type " +
                        std::to_string(static_cast<int>(productType)) + " into output type " +
                        std::to_string(static_cast<int>(cType));
      THROW_EXCEPTION(msg.c_str());
    }
  }

  // The GEMM is enqueued: record its device uses (stream-ordered lifetime of every buffer it reads
  // or writes, including the alpha/beta scalars and their temporaries).
  for (int i = 0; i < bS; ++i) NDArray::registerSpecialUse({pC[i]}, {pA[i], pB[i]});
  NDArray::registerSpecialUse({}, {alphaDevice, betaDevice});
  if (scaledProducts) {
    NDArray::registerSpecialUse(products, {});
    NDArray::registerSpecialUse({}, {scaleAlpha, scaleBeta});
  }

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
