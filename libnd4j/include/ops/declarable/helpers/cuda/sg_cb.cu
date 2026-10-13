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
#include <array/NDArrayFactory.h>
#include <execution/cuda/LaunchDims.h>
#include <memory/cuda/CudaMemoryPool.h>
#include <ops/declarable/helpers/sg_cb.h>

#include "helpers/DebugHelper.h"


#define HS_MAX_EXP 6.0f

namespace sd {
namespace ops {
namespace helpers {





template <typename T>
SD_KERNEL SD_INLINE void hSoftmaxKernel(void *vsyn0, void *vsyn1, void *vexpTable, void *vneu1e, double alpha, int vectorLength,
                              int code, int expLength, bool isInference) {
  auto syn0 = reinterpret_cast<T *>(vsyn0);
  auto syn1 = reinterpret_cast<T *>(vsyn1);
  auto expTable = reinterpret_cast<T *>(vexpTable);
  auto neu1e = reinterpret_cast<T *>(vneu1e);

  T dot(0.0f);
  T g(0.0f);
  T f(0.0f);

  // dot
  for (int e = 0; e < vectorLength; e++) {
    dot += syn0[e] * syn1[e];
  }

  // gradient
  if (dot < (T)-HS_MAX_EXP || dot >= (T)HS_MAX_EXP) return;

  int idx = static_cast<int>((dot + HS_MAX_EXP) * ((float)expLength / HS_MAX_EXP / 2.0f));

  if (idx >= expLength || idx < 0) return;

  f = expTable[idx];
  g = (static_cast<T>(1.0f) - static_cast<T>(code) - f) * (T)alpha;

  // axpy1

  for (int e = 0; e < vectorLength; e++) {
    neu1e[e] = g * syn1[e] + neu1e[e];
  }

  // axpy2
  if (!isInference) {
    for (int e = 0; e < vectorLength; e++) {
      syn1[e] = g * syn0[e] + syn1[e];
    }
  }
}

template <typename T>
void hSoftmax_(void *vsyn0, void *vsyn1, void *vexpTable, void *vneu1e, double alpha, int vectorLength, int code,
               int expLength, bool isInference, cudaStream_t *stream) {
  hSoftmaxKernel<T>
      <<<1, 1, 128, *stream>>>(vsyn0, vsyn1, vexpTable, vneu1e, alpha, vectorLength, code, expLength, isInference);
  sd::DebugHelper::checkErrorCode(stream, "hSoftmaxKernel failed");

}
BUILD_SINGLE_TEMPLATE(void hSoftmax_, (void *vsyn0, void *vsyn1, void *vexpTable, void *vneu1e, double alpha, int vectorLength, int code, int expLength, bool isInference, cudaStream_t *stream), SD_FLOAT_TYPES);

template <typename T>
SD_KERNEL SD_INLINE void nSamplingKernel(void *vsyn0, void *vsyn1Neg, void *vexpTable, void *vneu1e, double alpha,
                               int vectorLength, int code, int expLength, bool isInference) {
  auto syn0 = reinterpret_cast<T *>(vsyn0);
  auto syn1Neg = reinterpret_cast<T *>(vsyn1Neg);
  auto expTable = reinterpret_cast<T *>(vexpTable);
  auto neu1e = reinterpret_cast<T *>(vneu1e);

  T dot = (T)0.0f;
  T g = (T)0.0f;

  for (int e = 0; e < vectorLength; e++) {
    dot += syn0[e] * syn1Neg[e];
  }

  if (dot > HS_MAX_EXP)
    g = (code - 1) * alpha;
  else if (dot < (T)-HS_MAX_EXP)
    g = (code - 0) * alpha;
  else {
    int idx = (int)((dot + (T)HS_MAX_EXP) * ((T)expLength / HS_MAX_EXP / 2.0));
    if (idx >= expLength) return;

    if (idx < 0) return;

    g = ((T)code - expTable[idx]) * alpha;
  }

  // axpy1
  for (int e = 0; e < vectorLength; e++) {
    neu1e[e] = g * syn1Neg[e] + neu1e[e];
  }

  // axpy2
  if (!isInference) {
    for (int e = 0; e < vectorLength; e++) {
      syn1Neg[e] = g * syn0[e] + syn1Neg[e];
    }
  }
}

template <typename T>
void nSampling_(void *vsyn0, void *vsyn1Neg, void *vexpTable, void *vneu1e, double alpha, int vectorLength, int code,
                int expLength, bool isInference, cudaStream_t *stream) {
  nSamplingKernel<T>
      <<<1, 1, 128, *stream>>>(vsyn0, vsyn1Neg, vexpTable, vneu1e, alpha, vectorLength, code, expLength, isInference);
  sd::DebugHelper::checkErrorCode(stream, "nSamplingKernel failed");

}
BUILD_SINGLE_TEMPLATE(void nSampling_, (void *vsyn0, void *vsyn1Neg, void *vexpTable, void *vneu1e, double alpha, int vectorLength, int code, int expLength, bool isInference, cudaStream_t *stream), SD_FLOAT_TYPES);

/*
 * binarySearch - find element in haystack buffer (haystack - sorted device memory)
 * */
int binarySearch(const int *haystack, const int needle, const int totalElements) {
  int firstIndex = 0;
  int lastIndex = totalElements - 1;
  int halfIndex = sd::math::sd_floor<float, int>((lastIndex + firstIndex) / (float)2);

  while (haystack[halfIndex] != needle && firstIndex < lastIndex) {
    if (needle < haystack[halfIndex]) {
      lastIndex = halfIndex - 1;
    } else if (needle > haystack[halfIndex]) {
      firstIndex = halfIndex + 1;
    }
    halfIndex = sd::math::sd_floor<float, int>((lastIndex + firstIndex) / (float)2);
  }

  return (haystack[halfIndex] == needle) ? halfIndex : -1;
}
template <typename T>
SD_KERNEL SD_INLINE void addInfVectorKernel(T *neu1, T *infVector, int vectorLength) {
  auto start = blockIdx.x * blockDim.x + threadIdx.x;
  auto step = blockDim.x * gridDim.x;

  for (auto i = start; i < vectorLength; i += step) {
    neu1[i] += infVector[i];
  }
}

template <typename T>
void skipgram_(NDArray &s0, NDArray &s1, NDArray &s1n, NDArray &expTableV, NDArray &negTableV, NDArray &infV,
               int target, int ngStarter, NDArray &indices, NDArray &codes, double alpha, LongType randomValue,
               const int hsRounds, const int nsRounds) {
  auto syn0 = reinterpret_cast<T *>(s0.specialBuffer());
  auto syn1 = reinterpret_cast<T *>(s1.specialBuffer());
  auto syn1Neg = reinterpret_cast<T *>(s1n.specialBuffer());
  auto expTable = reinterpret_cast<T *>(expTableV.specialBuffer());
  auto negTable = reinterpret_cast<T *>(negTableV.specialBuffer());
  auto infVector = reinterpret_cast<T *>(infV.specialBuffer());
  const int vocabSize = s0.sizeAt(0);
  const int vectorLength = s0.sizeAt(1);
  const int expLength = expTableV.lengthOf();
  const int negLength = negTableV.lengthOf();
  auto stream = s0.getContext()->getCudaStream();
  // Prepare device coherence: kernels write syn0/syn1/syn1Neg/infV, read expTableV/negTableV.
  // neu1eArr is a local temporary, not an NDArray input — no prepare needed.
  NDArray::prepareSpecialUse({&s0, &s1, &s1n, &infV}, {&expTableV});
  // indices/codes (t<int>/t<int8_t>) and negTableV (e<int>) are read on the host; bring to primary.
  NDArray::preparePrimaryUse({}, {&indices, &codes, &negTableV});

  std::vector<sd::LongType> neuShape = {vectorLength};
  NDArray neu1eArr('c', neuShape, DataTypeUtils::fromT<T>(), s0.getContext());
  neu1eArr.nullify();
  T *neu1e = reinterpret_cast<T*>(neu1eArr.specialBuffer());
  // hierarchic softmax goes first (if enabled)

  auto syn0row = infVector != nullptr ? infVector : syn0 + (target * vectorLength);
  auto irow = 0;
  if (hsRounds > 0) {
    for (int r = 0; r < hsRounds; r++) {
      irow = indices.t<int>(r);
      if (irow < 0 || irow >= vocabSize) break;

      hSoftmax_<T>(syn0row, syn1 + (irow * vectorLength), expTable, neu1e, alpha, vectorLength, codes.t<int8_t>(r),
                   expLength, infVector != nullptr, stream);
    }
  }

  // negative sampling goes second (if enabled)
  auto nsStarter = ngStarter;
  irow = nsStarter;
  if (nsRounds > 0) {
    for (int r = 0; r < nsRounds + 1; r++) {
      if (r == 0) {
        // target is known in advance
      } else {
        randomValue = randomValue * (unsigned long long)25214903917 + 11;
        auto idx = sd::math::sd_abs<LongType,LongType>((randomValue >> 16) % negLength);
        irow = idx >= negLength ? -1 : negTableV.e<int>(idx);

        if (irow < 0 || irow >= vocabSize) irow = randomValue % (vocabSize - 1) + 1;
        if (irow == nsStarter) continue;
      }

      nSampling_<T>(syn0row, syn1Neg + (irow * vectorLength), expTable, neu1e, alpha, vectorLength, r == 0 ? 1 : 0,
                    expLength, infVector != nullptr, stream);
    }
  }

  {
    dim3 w2vDims = getLaunchDims("word2vec");
    if (infVector == nullptr) {
      addInfVectorKernel<T><<<w2vDims.y, w2vDims.x, w2vDims.z, *stream>>>(syn0row, neu1e, vectorLength);
    } else {
      addInfVectorKernel<T><<<w2vDims.y, w2vDims.x, w2vDims.z, *stream>>>(infVector, neu1e, vectorLength);
    }
    sd::DebugHelper::checkErrorCode(stream, "addInfVectorKernel failed");
  }
  // No sync: nothing device-written is read on the host here; neu1eArr's device free is ordered
  // after the kernels that use it (DataBuffer free ordering).

  NDArray::registerPrimaryUse({}, {&indices, &codes, &negTableV});
  NDArray::registerSpecialUse({&s0, &s1, &s1n, &infV}, {&expTableV});
}
BUILD_SINGLE_TEMPLATE( void skipgram_,
                      (NDArray & syn0, NDArray &syn1, NDArray &syn1Neg, NDArray &expTable, NDArray &negTable,
                       NDArray &infVector, int target, int ngStarter, NDArray &indices, NDArray &codes, double alpha,
                       sd::LongType randomValue, const int hsRounds, const int nsRounds),
                      SD_FLOAT_TYPES);

/*
 * batched version of skipgram routine
 * */
template <typename T>
void skipgramBatchExec_(NDArray &s0, NDArray &s1, NDArray &s1n, NDArray &expTableV, NDArray &negTableV,
                        NDArray &targets, NDArray &negStarters, NDArray &indices, NDArray &codes, NDArray &lr,
                        NDArray &nextRandom, const int nsRounds, const bool preciseMode, const int numThreads) {
  auto stream = s0.getContext()->getCudaStream();
  // Device kernels write s0/s1/s1n; read expTableV.
  NDArray::prepareSpecialUse({&s0, &s1, &s1n}, {&expTableV});
  // negTableV, targets, indices, codes, lr, nextRandom, negStarters are all read on the host.
  NDArray::preparePrimaryUse({}, {&negTableV, &targets, &indices, &codes, &lr, &nextRandom, &negStarters});
  const auto expTable = reinterpret_cast<T *>(expTableV.specialBuffer());
  const auto negTable = reinterpret_cast<T *>(negTableV.buffer());
  const auto infVector = (T *) nullptr;

  const int vocabSize = s0.sizeAt(0);
  const int vectorLength = s0.sizeAt(1);
  const int expLength = expTableV.lengthOf();
  const int negLength = negTableV.lengthOf();


  const auto idxShift = indices.isEmpty() ? 0 : indices.sizeAt(1);
  const auto hsRounds = codes.isEmpty() ? 0 : codes.sizeAt(1);

  // regular mode provides 0 guarantees for reproducibility
  auto numTargets = targets.lengthOf();
  auto bTarget = reinterpret_cast<int *>(targets.buffer());
  auto bIndices = reinterpret_cast<int *>(indices.buffer());
  auto bCodes = reinterpret_cast<int8_t *>(codes.buffer());

  for (int t = 0; t < numTargets; t++) {
    std::vector<sd::LongType> neuShape = {vectorLength};
    NDArray neu1eArr('c', neuShape, DataTypeUtils::fromT<T>(), s0.getContext());
    neu1eArr.nullify();
    T *neu1e = reinterpret_cast<T*>(neu1eArr.specialBuffer());

    auto target = bTarget[t];
    auto alpha = lr.e<double>(t);
    unsigned long long randomValue = nextRandom.e<LongType>(t);

    auto syn0row = reinterpret_cast<T *>(s0.specialBuffer()) + (target * vectorLength);

    if (hsRounds > 0) {
      int irow = 0;
      auto cShift = t * idxShift;

      for (int e = 0; e < hsRounds; e++) {
        irow = bIndices[e + cShift];
        if (irow < 0 || irow >= vocabSize) continue;

        auto syn1row = reinterpret_cast<T *>(s1.specialBuffer()) + (irow * vectorLength);
        auto code = bCodes[e + cShift];

        hSoftmax_<T>(syn0row, syn1row, expTable, neu1e, alpha, vectorLength, code, expLength, false, stream);
      }
    }

    if (nsRounds > 0) {
      int irow = negStarters.e<int>(t);
      int nsStarter = irow;
      for (int r = 0; r < nsRounds + 1; r++) {
        if (r == 0) {
          // target is known in advance
        } else {
          randomValue = randomValue * (unsigned long long)25214903917 + 11;
          auto idx = sd::math::sd_abs<LongType,LongType>((randomValue >> 16) % negLength);
          irow = idx >= negLength ? -1 : static_cast<int>(negTable[idx]);

          if (irow < 0 || irow >= vocabSize) irow = randomValue % (vocabSize - 1) + 1;

          if (irow == nsStarter) continue;
        }
        auto syn1row = reinterpret_cast<T *>(s1n.specialBuffer()) + (irow * vectorLength);

        nSampling_<T>(syn0row, syn1row, expTable, neu1e, alpha, vectorLength, r == 0 ? 1 : 0, expLength, false, stream);
      }
    }
    {
      dim3 w2vDims = getLaunchDims("word2vec");
      addInfVectorKernel<T><<<w2vDims.y, w2vDims.x, w2vDims.z, *stream>>>(syn0row, neu1e, vectorLength);
      sd::DebugHelper::checkErrorCode(stream, "addInfVectorKernel failed");
    }
    // No per-target sync: the next target's kernels are stream-ordered after this one, the host
    // only reads input tables, and neu1eArr's device free is ordered after its uses.
  }
  NDArray::registerPrimaryUse({}, {&negTableV, &targets, &indices, &codes, &lr, &nextRandom, &negStarters});
  NDArray::registerSpecialUse({&s0, &s1, &s1n}, {&expTableV});
}
BUILD_SINGLE_TEMPLATE( void skipgramBatchExec_,
                      (NDArray & s0, NDArray &s1, NDArray &s1n, NDArray &expTable, NDArray &negTable, NDArray &targets,
                       NDArray &negStarters, NDArray &indices, NDArray &codes, NDArray &lr, NDArray &nextRandom,
                       const int nsRounds, const bool preciseMode, const int numThreads),
                      SD_FLOAT_TYPES);


void skipgram(NDArray &syn0, NDArray &syn1, NDArray &syn1Neg, NDArray &expTable, NDArray &negTable, NDArray &target,
              NDArray &ngStarter, int nsRounds, NDArray &indices, NDArray &codes, NDArray &alpha, NDArray &randomValue,
              NDArray &inferenceVector, const bool preciseMode, const int numWorkers,const int iterations,double minLearningRate) {
  auto xType = syn0.dataType();
  // single round case
  if ((ngStarter.isScalar() && !ngStarter.isEmpty()) || (target.isScalar() && !target.isEmpty())) {
    auto hsRounds = codes.lengthOf();
    NDArray::preparePrimaryUse({}, {&target, &ngStarter, &alpha, &randomValue});
    auto targetV = target.isEmpty() ? -1 : target.e<int>(0);
    auto starterV = ngStarter.isEmpty() ? -1 : ngStarter.e<int>(0);
    auto alphaV = alpha.e<double>(0);
    auto randomV = randomValue.e<LongType>(0);
    NDArray::registerPrimaryUse({}, {&target, &ngStarter, &alpha, &randomValue});
    BUILD_SINGLE_SELECTOR(xType, skipgram_,
                          (syn0, syn1, syn1Neg, expTable, negTable, inferenceVector, targetV, starterV, indices, codes,
                           alphaV, randomV, hsRounds, nsRounds),
                          SD_FLOAT_TYPES);
  } else if (ngStarter.isVector() || target.isVector()) {
    BUILD_SINGLE_SELECTOR(xType, skipgramBatchExec_,
                          (syn0, syn1, syn1Neg, expTable, negTable, target, ngStarter, indices, codes, alpha,
                           randomValue, nsRounds, preciseMode, numWorkers),
                          SD_FLOAT_TYPES);
  } else
    THROW_EXCEPTION("SkipGram: target must have rank 0 or 1");
}


void skipgramInference(NDArray &syn0, NDArray &syn1, NDArray &syn1Neg, NDArray &expTable, NDArray &negTable, int target,
                       int ngStarter, int nsRounds, NDArray &indices, NDArray &codes, double alpha,
                       LongType randomValue,
                       NDArray &inferenceVector, const bool preciseMode, const int numWorkers,double minLearningRate,const int iterations) {
  auto xType = syn0.dataType();
  auto hsRounds = codes.lengthOf();


  /**
   * void skipgram_(NDArray &s0, NDArray &s1, NDArray &s1n, NDArray &expTableV, NDArray &negTableV, NDArray &infV,
int target, int ngStarter, NDArray &indices, NDArray &codes, double alpha, sd::LongType randomValue,
const int hsRounds, const int nsRounds)
   */


  BUILD_SINGLE_SELECTOR(xType, skipgram_,
                        (syn0, syn1, syn1Neg, expTable, negTable, inferenceVector, target, ngStarter, indices, codes,
                         alpha, randomValue, hsRounds, nsRounds),
                        SD_FLOAT_TYPES);
}





template <typename T>
static SD_KERNEL SD_INLINE void checkContextKernel(int *context, T *syn0, T *neu1, int contextWidth, int vectorLength,
                                         int vocabSize) {
  __shared__ bool hasError;
  if (0 == threadIdx.x) {
    hasError = false;
  }
  auto start = blockIdx.x * blockDim.x + threadIdx.x;
  auto step = blockDim.x * gridDim.x;

  for (int c = start; c < contextWidth; c += step) {
    if (context[c] >= vocabSize) hasError = true;  // THROW_EXCEPTION("Bad context 4");
    if (!hasError) {
      T *syn0word = syn0 + (context[c] * vectorLength);

      for (int i = 0; i < vectorLength; i++) {
        neu1[i] += syn0word[i];
      }
    }
  }
  if (threadIdx.x == 0) {
    if (hasError) neu1[0] = DataTypeUtils::infOrMax<T>();
  }
  __syncthreads();
}

template <typename T>
SD_KERNEL SD_INLINE void shiftKernel(T *neu1, T *infVector, int contextWidth, int vectorLength) {
  auto start = blockIdx.x * blockDim.x + threadIdx.x;
  auto step = blockDim.x * gridDim.x;

  for (int i = start; i < vectorLength; i += step) {
    neu1[i] /= contextWidth + int(infVector != nullptr);  // ? 1 : 0);
  }
}

template <typename T>
SD_KERNEL SD_INLINE void fillUpSynonymsKernel(int starter, int contextWidth, int vectorLength, int *lockedWords, int *context,
                                    T *neu1e, T *syn0) {
  auto start = threadIdx.x + blockIdx.x * blockDim.x;
  auto step = blockDim.x * gridDim.x;

  for (int c = starter + start; c < contextWidth; c += step) {
    if (lockedWords[c] == 1) continue;

    T *syn0word = syn0 + (context[c] * vectorLength);

    for (int i = 0; i < vectorLength; i++) {
      syn0word[i] += neu1e[i];
    }
  }
}

template <typename T>
void cbow_(LaunchContext *lc, void *vsyn0, void *vsyn1, void *vsyn1Neg, void *vexpTable, void *vnegTable,
           void *vinfVector, int target, int ngStarter, int *context, int *lockedWords, int *indices, int8_t *codes,
           double alpha, LongType randomValue, const int contextWidth, const int hsRounds, const int nsRounds,
           const int vocabSize, const int vectorLength, const int expLength, const int negLength, const int numLabels,
           const bool trainWords) {
  auto syn0 = reinterpret_cast<T *>(vsyn0);
  auto syn1 = reinterpret_cast<T *>(vsyn1);
  auto syn1Neg = reinterpret_cast<T *>(vsyn1Neg);
  auto expTable = reinterpret_cast<T *>(vexpTable);
  auto negTable = reinterpret_cast<T *>(vnegTable);
  auto infVector = reinterpret_cast<T *>(vinfVector);
  auto stream = lc->getCudaStream();
  // The context-validity flag below is read back on the host to decide whether to throw. Under
  // CUDA graph capture recorded work has not run, so that readback is impossible: reject capture.
  if (sd::DebugHelper::inGraphCapture(stream))
    THROW_EXCEPTION("cbow: context validation reads a device-produced flag on the host and cannot run under "
                    "CUDA graph capture");

  std::vector<sd::LongType> neuShape = {vectorLength};
  NDArray neu1Arr('c', neuShape, DataTypeUtils::fromT<T>(), lc);
  NDArray neu1eArr('c', neuShape, DataTypeUtils::fromT<T>(), lc);
  neu1Arr.nullify();
  neu1eArr.nullify();
  T *neu1  = reinterpret_cast<T*>(neu1Arr.specialBuffer());
  T *neu1e = reinterpret_cast<T*>(neu1eArr.specialBuffer());

  // building neu1 for current window
  checkContextKernel<T><<<1, 1, 128, *stream>>>(context, syn0, neu1, contextWidth, vectorLength, vocabSize);
  sd::DebugHelper::checkErrorCode(stream, "checkContextKernel failed");

  T checkVal;
  const cudaError_t err =
      sd::memory::CudaMemoryPool::memcpyAsync(&checkVal, neu1, sizeof(T), cudaMemcpyDeviceToHost, *stream);
  if (err != cudaSuccess)
    THROW_EXCEPTION(("cbow: readback of the context-validity flag failed: " +
                     std::string(cudaGetErrorString(err))).c_str());
  // Host readback: checkVal is read on the host next.
  sd::DebugHelper::syncForHostRead(stream, "cbow: context-validity flag");
  if (DataTypeUtils::infOrMax<T>() == checkVal) THROW_EXCEPTION("Bad context 4");
  // for inference we add additional inference vector
  if (infVector != nullptr) {
    dim3 w2vDims = getLaunchDims("word2vec");
    addInfVectorKernel<T><<<w2vDims.y, w2vDims.x, w2vDims.z, *stream>>>(neu1, infVector, vectorLength);
    sd::DebugHelper::checkErrorCode(stream, "addInfVectorKernel failed");

  }

  // average neu1
  if (contextWidth > 0) {
    shiftKernel<T><<<128, 256, 128, *stream>>>(neu1, infVector, contextWidth, vectorLength);
    sd::DebugHelper::checkErrorCode(stream, "shiftKernel failed");

  }

  // softmax round
  if (hsRounds > 0) {
    for (int i = 0; i < hsRounds; i++) {
      if (indices[i] < 0 || indices[i] >= vocabSize) THROW_EXCEPTION("Bad context 5");
      T *syn1Shifted = syn1 + (indices[i] * vectorLength);
      hSoftmax_<T>(neu1, syn1Shifted, expTable, neu1e, alpha, vectorLength, codes[i], expLength, infVector != nullptr,
                   stream);
    }
  }

  auto nsStarter = ngStarter;
  auto irow = nsStarter;
  if (nsRounds > 0) {
    for (int r = 0; r < nsRounds + 1; r++) {
      if (r == 0) {
        // target is known in advance
      } else {
        randomValue = randomValue * (unsigned long long)25214903917 + 11;
        auto idx = sd::math::sd_abs<LongType,LongType>((randomValue >> 16) % negLength);
        irow = idx >= negLength ? -1 : static_cast<int>(negTable[idx]);

        if (irow < 0 || irow >= vocabSize) irow = randomValue % (vocabSize - 1) + 1;
        if (irow == nsStarter) continue;
      }

      nSampling_<T>(neu1, syn1Neg + (irow * vectorLength), expTable, neu1e, alpha, vectorLength, r == 0 ? 1 : 0,
                    expLength, infVector != nullptr, stream);
    }
  }

  // if we don't train words - we skip start of idxSyn0
  int starter = trainWords == 1 ? 0 : contextWidth - numLabels;

  // propagate neu1e -> syn0
  if (infVector == nullptr) {
    fillUpSynonymsKernel<T>
        <<<1, 1, 128, *stream>>>(starter, contextWidth, vectorLength, lockedWords, context, neu1e, syn0);
    sd::DebugHelper::checkErrorCode(stream, "fillUpSynonymsKernel failed");

  } else {
    // infVector and neu1e are both device pointers — must use a kernel, not a host loop
    dim3 w2vDims = getLaunchDims("word2vec");
    addInfVectorKernel<T><<<w2vDims.y, w2vDims.x, w2vDims.z, *stream>>>(infVector, neu1e, vectorLength);
    sd::DebugHelper::checkErrorCode(stream, "addInfVectorKernel (cbow infVector) failed");
  }
  // No sync: nothing device-written is read on the host after this point; the local neu1/neu1e
  // arrays are freed after their uses on the stream (DataBuffer free ordering).
}
BUILD_SINGLE_TEMPLATE( void cbow_,
                      (LaunchContext * lc, void *syn0, void *syn1, void *syn1Neg, void *expTable, void *vnegTable,
                       void *vinfVector, int target, int ngStarter, int *context, int *lockedWords, int *indices,
                       int8_t *codes, double alpha, sd::LongType randomValue, const int contextWidth,
                       const int hsRounds, const int nsRounds, const int vocabSize, const int vectorLength,
                       const int expLength, const int negLength, const int numLabels, const bool trainWords),
                      SD_FLOAT_TYPES);



void cbowInference(NDArray &syn0, NDArray &syn1, NDArray &syn1Neg, NDArray &expTable, NDArray &negTable, int target,
                   int ngStarter, int nsRounds, NDArray &context, NDArray &lockedWords, NDArray &indices, NDArray &codes,
                   double alpha, LongType randomValue, int numLabels, NDArray &inferenceVector, const bool trainWords,
                   int numWorkers,int iterations,double minLearningRate) {
  THROW_EXCEPTION("cbow:: cbow inference not currently supported please use normal cbow");
}

template <typename T>
static SD_KERNEL SD_INLINE void buildCurrentWindowKernel(int vocabSize, int contextWidth, int vectorLength, int *bContext,
                                               T *syn0, T *neu1, int *actualContext, int e) {
  // building neu1 for current window
  auto start = blockIdx.x * blockDim.x + threadIdx.x;
  auto step = blockDim.x * gridDim.x;

  for (int c = start; c < contextWidth; c += step) {
    // getting next context word
    auto cContext = bContext[c + (e * contextWidth)];

    // skipping padded values
    if (cContext < 0) continue;



    T *syn0word = syn0 + (cContext * vectorLength);

    for (int i = 0; i < vectorLength; i++) neu1[i] += syn0word[i];

    atomicAdd(actualContext, 1);
  }
}

template <typename T>
SD_KERNEL SD_INLINE void arrangeNeuKernel(int vectorLength, T *neu1, T *infVector, int *actualContext) {
  auto start = blockIdx.x * blockDim.x + threadIdx.x;
  auto step = blockDim.x * gridDim.x;

  for (int i = start; i<vectorLength && * actualContext> 0; i += step)
    neu1[i] /= (*actualContext + int(infVector != nullptr));
}

template <typename T>
SD_KERNEL SD_INLINE void applyShiftKernel(int *bContext, int *bLocker, T *syn0, T *neu1e, int contextWidth, int vectorLength,
                                int e, int starter) {
  auto step = blockDim.x * gridDim.x;
  auto start = blockDim.x * blockIdx.x + threadIdx.x;

  for (int c = starter + start; c < contextWidth; c += step) {
    // getting context
    auto cContext = bContext[c + (e * contextWidth)];
    auto cLock = bLocker[c + (e * contextWidth)];

    // skipping padded values
    if (cContext < 0 || cLock == 1) continue;


    // one word from context
    T *syn0word = syn0 + (cContext * vectorLength);

    for (int i = 0; i < vectorLength; i++) syn0word[i] += neu1e[i];
  }
}

template <typename T>
void cbowBatchExec_(LaunchContext *lc, NDArray &s0, NDArray &s1, NDArray &s1n, void *vexpTable, void *vnegTable,
                    void *vinfVector, NDArray &context, NDArray &lockedWords, NDArray &targets, NDArray &negStarters,
                    NDArray &indices, NDArray &codes, NDArray &lr, NDArray &nextRandom, NDArray &nLabels,
                    const int nsRounds, const int vocabSize, const int vectorLength, const int expLength,
                    const int negLength, const bool trainWords, const int numThreads) {
  const auto syn0 = reinterpret_cast<T *>(s0.specialBuffer());      // bufferAsT<T>();
  const auto syn1 = reinterpret_cast<T *>(s1.specialBuffer());      // bufferAsT<T>();
  const auto syn1Neg = reinterpret_cast<T *>(s1n.specialBuffer());  // bufferAsT<T>();

  const auto expTable = reinterpret_cast<T *>(vexpTable);
  const auto negTable = reinterpret_cast<T *>(vnegTable);
  const auto infVector = reinterpret_cast<T *>(vinfVector);

  auto stream = lc->getCudaStream();
  // Device kernels write s0/s1/s1n; read context and lockedWords (via device pointers).
  NDArray::prepareSpecialUse({&s0, &s1, &s1n}, {&context, &lockedWords});
  // indices, codes, negStarters, lr, nLabels, nextRandom are read on the host.
  NDArray::preparePrimaryUse({}, {&indices, &codes, &negStarters, &context, &lr, &nLabels, &nextRandom});

  // const auto numThreads = omp_get_max_threads();
  const auto idxShift = indices.isEmpty() ? 0 : indices.sizeAt(1);
  const auto hsRounds = codes.isEmpty() ? 0 : codes.sizeAt(1);
  const auto numTargets = context.sizeAt(0);
  const int contextWidth = context.sizeAt(1);
  const auto dContext = context.dataBuffer()->specialAsT<int>();
  const auto dLocker =
      lockedWords.dataBuffer()->specialAsT<int>();
  const auto bIndices = indices.dataBuffer()->primaryAsT<int>();
  const auto bCodes =
      codes.dataBuffer()->primaryAsT<int8_t>();
  const auto bStarters =
      negStarters.dataBuffer()->primaryAsT<int>();
  const auto numIndices = indices.isEmpty() ? 0 : indices.sizeAt(1);
  // PRAGMA_OMP_PARALLEL_FOR_ARGS(num_threads(numThreads) private(sneu1, sneu1e))
  // NDArray neuVector('c', {vectorLength}, DataTypeUtils::fromT<T>());
  // auto neuEVector = neuVector; //NDArrayFactory::create<T>('c', {vectorLength});
  std::vector<sd::LongType> neuShape = {vectorLength};
  std::vector<sd::LongType> oneShape = {1};
  NDArray neu1Arr('c', neuShape, DataTypeUtils::fromT<T>(), lc);
  NDArray neu1eArr('c', neuShape, DataTypeUtils::fromT<T>(), lc);
  NDArray actualContextArr('c', oneShape, DataTypeUtils::fromT<int>(), lc);
  neu1Arr.nullify();
  neu1eArr.nullify();
  actualContextArr.nullify();
  T   *neu1          = reinterpret_cast<T*>(neu1Arr.specialBuffer());
  T   *neu1e         = reinterpret_cast<T*>(neu1eArr.specialBuffer());
  int *actualContext = reinterpret_cast<int*>(actualContextArr.specialBuffer());

  for (int e = 0; e < numTargets; e++) {
    auto alpha = lr.e<double>(e);
    auto numLabels = nLabels.isEmpty() ? 0 : nLabels.e<LongType>(e);

    const cudaError_t memsetStatus = sd::memory::CudaMemoryPool::memsetAsync(actualContext, 0, sizeof(int), *stream);
    if (memsetStatus != cudaSuccess)
      THROW_EXCEPTION(("cbowBatchExec: clearing the context counter failed: " +
                       std::string(cudaGetErrorString(memsetStatus))).c_str());
    buildCurrentWindowKernel<T>
        <<<1, 1, 128, *stream>>>(vocabSize, contextWidth, vectorLength, dContext, syn0, neu1, actualContext, e);
    sd::DebugHelper::checkErrorCode(stream, "buildCurrentWindowKernel failed");

    arrangeNeuKernel<T><<<1, 1, 128, *stream>>>(vectorLength, neu1, infVector, actualContext);
    sd::DebugHelper::checkErrorCode(stream, "arrangeNeuKernel failed");

    // hierarchic softmax step
    if (!indices.isEmpty()) {
      for (int i = 0; i < numIndices; i++) {
        const int cIndex = bIndices[(e * numIndices) + i];
        const int cCode = bCodes[(e * numIndices) + i];

        // we're skipping padded values
        if (cIndex < 0) continue;

        if (cIndex >= vocabSize) THROW_EXCEPTION("Index can't be > vocab size");

        hSoftmax_<T>(neu1, syn1 + (cIndex * vectorLength), expTable, neu1e, alpha, vectorLength, cCode, expLength,
                     false, stream);
      }
    }

    // negative sampling step
    if (!negStarters.isEmpty() && nsRounds > 0) {
      int irow = bStarters[e];
      const int nsStarter = irow;
      unsigned long long randomValue = nextRandom.e<LongType>(e);

      for (int r = 0; r < nsRounds + 1; r++) {
        // we're skipping rng on 0 step
        if (r != 0) {
          randomValue = randomValue * (unsigned long long)25214903917 + 11;
          auto idx = sd::math::sd_abs<LongType,LongType>((randomValue >> 16) % negLength);
          irow = idx >= negLength ? -1 : static_cast<int>(negTable[idx]);

          if (irow < 0 || irow >= vocabSize) irow = randomValue % (vocabSize - 1) + 1;
          if (irow == nsStarter) continue;

          nSampling_<T>(neu1, syn1Neg + (irow * vectorLength), expTable, neu1e, alpha, vectorLength,
                        r == 0 ? 1 : 0, expLength, infVector != nullptr, stream);
        } else {
          nSampling_<T>(neu1, syn1Neg + (irow * vectorLength), expTable, neu1e, alpha, vectorLength,
                        r == 0 ? 1 : 0, expLength, infVector != nullptr, stream);
        }

      }
    }

    // if we're skipping labels
    int starter = trainWords == 1 ? 0 : contextWidth - numLabels;

    // applying previously averaged results
    applyShiftKernel<T><<<1, 1, 128, *stream>>>(dContext, dLocker, syn0, neu1e, contextWidth, vectorLength, e, starter);

    sd::DebugHelper::checkErrorCode(stream, "applyShiftKernel failed");

  }
  // No sync before the locals go out of scope: neu1/neu1e/actualContext device frees are ordered
  // after the kernels that use them (DataBuffer free ordering).

  NDArray::registerPrimaryUse({}, {&indices, &codes, &negStarters, &context, &lr, &nLabels, &nextRandom});
  NDArray::registerSpecialUse({&s0, &s1, &s1n}, {&context, &lockedWords});
}
BUILD_SINGLE_TEMPLATE( void cbowBatchExec_,
                      (LaunchContext * lc, NDArray &s0, NDArray &s1, NDArray &s1n, void *vexpTable, void *vnegTable,
                       void *vinfVector, NDArray &context, NDArray &lockedWords, NDArray &targets, NDArray &negStarters,
                       NDArray &indices, NDArray &codes, NDArray &lr, NDArray &nextRandom, NDArray &nLabels,
                       const int nsRounds, const int vocabSize, const int vectorLength, const int expLength,
                       const int negLength, const bool trainWords, const int numThreads),
                      SD_FLOAT_TYPES);

void cbow(NDArray &syn0, NDArray &syn1, NDArray &syn1Neg, NDArray &expTable, NDArray &negTable, NDArray &target,
          NDArray &ngStarter, int nsRounds, NDArray &context, NDArray &lockedWords, NDArray &indices, NDArray &codes,
          NDArray &alpha, NDArray &randomValue, NDArray &numLabels, NDArray &inferenceVector, const bool trainWords,
          int numWorkers,double minLearningRate,const int iterations) {
  auto xType = syn0.dataType();
  auto lc = context.getContext();
  // Device kernels write syn0/syn1/syn1Neg; read expTable/negTable/context/lockedWords/inferenceVector.
  NDArray::prepareSpecialUse(
      {&syn0, &syn1, &syn1Neg},
      {&expTable, &negTable, &context, &lockedWords, &inferenceVector});
  // target, ngStarter, alpha, randomValue, numLabels, indices, codes are read on the host.
  NDArray::preparePrimaryUse({}, {&target, &ngStarter, &alpha, &randomValue, &numLabels, &indices, &codes, &negTable});
  if ((context.rankOf() == 0 || context.rankOf() == 1) && (indices.rankOf() == 1 || indices.rankOf() == 0)) {
    // single round case
    auto hsRounds = codes.lengthOf();
    BUILD_SINGLE_SELECTOR(
        xType, cbow_,
        (lc, syn0.specialBuffer(), syn1.specialBuffer(), syn1Neg.specialBuffer(), expTable.specialBuffer(),
         negTable.buffer(), inferenceVector.specialBuffer(), target.isEmpty() ? -1 : target.e<int>(0),
         ngStarter.isEmpty() ? -1 : ngStarter.e<int>(0), reinterpret_cast<int *>(context.specialBuffer()),
         reinterpret_cast<int *>(lockedWords.specialBuffer()), reinterpret_cast<int *>(indices.buffer()),
         reinterpret_cast<int8_t *>(codes.buffer()), alpha.e<double>(0), randomValue.e<sd::LongType>(0),
         (int)context.lengthOf(), hsRounds, nsRounds, (int)syn0.sizeAt(0), (int)syn0.sizeAt(1),
         (int)expTable.lengthOf(), (int)negTable.lengthOf(), numLabels.isEmpty() ? 0 : numLabels.e<int>(0), trainWords),
        SD_FLOAT_TYPES);
  } else if (context.rankOf() == 2 && indices.rankOf() == 2) {
    // batch mode

    BUILD_SINGLE_SELECTOR(
        xType, cbowBatchExec_,
        (lc, syn0, syn1, syn1Neg, expTable.specialBuffer(), negTable.specialBuffer(), nullptr, context, lockedWords,
         target, ngStarter, indices, codes, alpha, randomValue, numLabels, nsRounds, syn0.sizeAt(0), syn0.sizeAt(1),
         expTable.lengthOf(), negTable.isEmpty() ? 0 : negTable.lengthOf(), trainWords, numWorkers),
        SD_FLOAT_TYPES);
  } else
    THROW_EXCEPTION("CBOW: context must have rank 0/1 or 2");

  NDArray::registerPrimaryUse({}, {&target, &ngStarter, &alpha, &randomValue, &numLabels, &indices, &codes, &negTable});
  NDArray::registerSpecialUse(
      {&syn0, &syn1, &syn1Neg},
      {&expTable, &negTable, &context, &lockedWords, &inferenceVector});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
