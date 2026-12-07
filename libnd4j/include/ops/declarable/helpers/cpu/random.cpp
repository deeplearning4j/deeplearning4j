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
//  @author sgazeos@gmail.com
//
#include <ops/declarable/helpers/random.h>
#include <memory>
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/RandomLauncher.h>
#include <helpers/ShapeUtils.h>
#include <system/Environment.h>
#include <algorithm>
#if NOT_EXCLUDED(OP_random)
namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuDecodeSpinPoolMaxThreads();
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
int cpuWideSpinPoolMaxThreads();
}  // namespace detail

namespace ops {
namespace helpers {

namespace {
inline bool randIsDenseC_(const LongType* shapeInfo) {
  if (shape::order(shapeInfo) != 'c' ||
      !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) {
    return false;
  }
  const int rank = shape::rank(shapeInfo);
  const LongType* shp = shape::shapeOf(shapeInfo);
  const LongType* str = shape::stride(shapeInfo);
  LongType expected = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
inline void randRunSpinOrParallel_(LongType totalTasks, LongType totalOps, Fn&& fn) {
  if (totalTasks <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (totalTasks <= 1 || physMax <= 1 || totalOps < 4096) {
    fn(0, totalTasks);
    return;
  }
  struct SpinCtx {
    Fn* fn;
    LongType total;
    int workers;
  };
  auto spinFn = [](int tid, void* raw) {
    auto* c = static_cast<SpinCtx*>(raw);
    const LongType s = (c->total * tid) / c->workers;
    const LongType e = (c->total * (tid + 1)) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  if (totalOps < 65536) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalOps / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

template <typename Z>
static void fillRandomGamma_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                             NDArray* output) {
  using C = RandomComputeT<Z>;
  LongType* parameterShape = nullptr;
  if (beta == nullptr) {
    parameterShape = alpha->shapeInfo();
  } else if (!ShapeUtils::evalBroadcastShapeInfo(alpha->shapeInfo(), beta->shapeInfo(), true, parameterShape,
                                                 context->getWorkspace())) {
    THROW_EXCEPTION("random_gamma: alpha and beta shapes are not broadcastable");
  }
  NDArray* alphas = randomParameter(alpha, parameterShape, DataTypeUtils::fromT<C>(), context);
  NDArray* rates = beta != nullptr ? randomParameter(beta, parameterShape, DataTypeUtils::fromT<C>(), context) : nullptr;

  const LongType outLen = output->lengthOf();
  if (outLen > 0) {
    NDArray::preparePrimaryUse({output}, {alphas, rates});
    const C* alphaBuf = alphas->bufferAsT<C>();
    const C* rateBuf = rates != nullptr ? rates->bufferAsT<C>() : nullptr;
    const LongType parameters = alphas->lengthOf();
    Z* outputBuf = output->bufferAsT<Z>();
    const LongType* outputShapeInfo = output->shapeInfo();

    if (randIsDenseC_(outputShapeInfo)) {
      randRunSpinOrParallel_(outLen, outLen * 8, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) {
          const LongType p = (parameters == 1) ? 0 : (i % parameters);
          outputBuf[i] = static_cast<Z>(sampleGamma<C>(rng, i, alphaBuf[p], rateBuf != nullptr ? rateBuf[p] : C(1)));
        }
      });
    } else {
      const LongType rank = shape::rank(outputShapeInfo);
      const LongType* outShape = shape::shapeOf(outputShapeInfo);
      const LongType* outStride = shape::stride(outputShapeInfo);
      randRunSpinOrParallel_(outLen, outLen * 8, [&](LongType start, LongType stop) {
        LongType coords[SD_MAX_RANK];
        LongType offset;
        for (LongType i = start; i < stop; ++i) {
          const LongType p = (parameters == 1) ? 0 : (i % parameters);
          const C sample = sampleGamma<C>(rng, i, alphaBuf[p], rateBuf != nullptr ? rateBuf[p] : C(1));
          INDEX2COORDS(i, rank, outShape, coords);
          COORDS2INDEX(rank, outStride, coords, offset);
          outputBuf[offset] = static_cast<Z>(sample);
        }
      });
    }
    NDArray::registerPrimaryUse({output}, {alphas, rates});
    rng.rewindH(outLen);
  }

  delete alphas;
  delete rates;
}

void fillRandomGamma(LaunchContext* context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                     NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomGamma_, (context, rng, alpha, beta, output), SD_FLOAT_TYPES);
}
BUILD_SINGLE_TEMPLATE( void fillRandomGamma_,
                      (LaunchContext * context, graph::RandomGenerator& rng, NDArray* alpha, NDArray* beta,
                       NDArray* output),
                      SD_FLOAT_TYPES);

template <typename Z>
static void fillRandomPoisson_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output) {
  using C = RandomComputeT<Z>;
  NDArray* lambdas = randomParameter(lambda, lambda->shapeInfo(), DataTypeUtils::fromT<C>(), context);

  const LongType outLen = output->lengthOf();
  if (outLen > 0) {
    NDArray::preparePrimaryUse({output}, {lambdas});
    const C* lambdaBuf = lambdas->bufferAsT<C>();
    const LongType parameters = lambdas->lengthOf();
    Z* outputBuf = output->bufferAsT<Z>();
    const LongType* outputShapeInfo = output->shapeInfo();

    if (randIsDenseC_(outputShapeInfo)) {
      randRunSpinOrParallel_(outLen, outLen * 8, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) {
          const LongType p = (parameters == 1) ? 0 : (i % parameters);
          outputBuf[i] = static_cast<Z>(samplePoisson<C>(rng, i, lambdaBuf[p]));
        }
      });
    } else {
      const LongType rank = shape::rank(outputShapeInfo);
      const LongType* outShape = shape::shapeOf(outputShapeInfo);
      const LongType* outStride = shape::stride(outputShapeInfo);
      randRunSpinOrParallel_(outLen, outLen * 8, [&](LongType start, LongType stop) {
        LongType coords[SD_MAX_RANK];
        LongType offset;
        for (LongType i = start; i < stop; ++i) {
          const LongType p = (parameters == 1) ? 0 : (i % parameters);
          const C sample = samplePoisson<C>(rng, i, lambdaBuf[p]);
          INDEX2COORDS(i, rank, outShape, coords);
          COORDS2INDEX(rank, outStride, coords, offset);
          outputBuf[offset] = static_cast<Z>(sample);
        }
      });
    }
    NDArray::registerPrimaryUse({output}, {lambdas});
    rng.rewindH(outLen);
  }

  delete lambdas;
}

void fillRandomPoisson(LaunchContext* context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomPoisson_, (context, rng, lambda, output), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void fillRandomPoisson_,
                      (LaunchContext * context, graph::RandomGenerator& rng, NDArray* lambda, NDArray* output),
                      SD_FLOAT_TYPES);

template <typename T>
void fillRandomUniform_(LaunchContext* context, graph::RandomGenerator& rng, NDArray* min, NDArray* max,
                        NDArray* output) {
  T minVal = T(0);
  T maxVal = DataTypeUtils::max<T>();
  if (min) minVal = min->t<T>(0);
  if (max) maxVal = max->t<T>(0);

  if (output->isR())
    RandomLauncher::fillUniform(context, rng, output, minVal, maxVal);
  else if (output->lengthOf() > 0) {
    const LongType outLen = output->lengthOf();
    if (randIsDenseC_(output->shapeInfo())) {
      T* outBuf = output->bufferAsT<T>();
      randRunSpinOrParallel_(outLen, outLen * 2, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) outBuf[i] = rng.relativeT<T>(i, minVal, maxVal);
      });
    } else {
      randRunSpinOrParallel_(outLen, outLen * 4, [&](LongType start, LongType stop) {
        for (LongType i = start; i < stop; ++i) output->r<T>(i) = rng.relativeT<T>(i, minVal, maxVal);
      });
    }
    rng.rewindH(outLen);
  }
}

void fillRandomUniform(LaunchContext* context, graph::RandomGenerator& rng, NDArray* min, NDArray* max,
                       NDArray* output) {
  BUILD_SINGLE_SELECTOR(output->dataType(), fillRandomUniform_, (context, rng, min, max, output), SD_NUMERIC_TYPES);
}

template <typename Tx, typename Tz>
void fillRandomMultiNomial_(LaunchContext* context, graph::RandomGenerator& rng, NDArray& input, NDArray& output,
                            const sd::LongType numOfSamples, const int dimC) {
  const Tx* x = input.bufferAsT<Tx>();
  Tz* z = output.bufferAsT<Tz>();

  Tx minVal = DataTypeUtils::min<Tx>();
  Tx maxVal = static_cast<Tx>(1.0);

  const int dimA = (0 == dimC) ? 1 : 0;
  const sd::LongType batchValue = output.sizeAt(dimC);
  const sd::LongType numOfClassX = input.sizeAt(dimA);

  const sd::LongType zDimAstride = output.stridesOf()[dimA];
  const sd::LongType xDimAstride = input.stridesOf()[dimA];
  const sd::LongType zDimCstride = output.stridesOf()[dimC];
  const sd::LongType xDimCstride = input.stridesOf()[dimC];

  const sd::LongType steps = output.lengthOf() * numOfClassX;
  const sd::LongType totalTasks = batchValue * numOfSamples;
  if (steps > 0 && totalTasks > 0) {
    const Tx negInf = -DataTypeUtils::infinityOrMax<Tx>();
    randRunSpinOrParallel_(totalTasks, steps * 4, [&](LongType start, LongType stop) {
      for (LongType task = start; task < stop; ++task) {
        const sd::LongType nBatchIndex = task / numOfSamples;
        const sd::LongType nSampleIndexInBatch = task % numOfSamples;
        const Tx* xTad = x + (nBatchIndex * xDimCstride);
        Tz* zTad = z + (nBatchIndex * zDimCstride);
        Tz& arg = zTad[nSampleIndexInBatch * zDimAstride];
        Tx Max = negInf;

        const sd::LongType baseIndex = (nBatchIndex * numOfSamples + nSampleIndexInBatch) * numOfClassX;
        if (xDimAstride == 1) {
          for (sd::LongType nClass = 0; nClass < numOfClassX; ++nClass) {
            const auto unifornLog =
                sd::math::sd_log<Tx, Tx>(-sd::math::sd_log<Tx, Tx>(rng.relativeT<Tx>(baseIndex + nClass, minVal, maxVal)));
            const Tx tValue = (xTad[nClass] - unifornLog);
            if (tValue > Max) {
              Max = tValue;
              arg = nClass;
            }
          }
        } else {
          for (sd::LongType nClass = 0; nClass < numOfClassX; ++nClass) {
            const auto unifornLog =
                sd::math::sd_log<Tx, Tx>(-sd::math::sd_log<Tx, Tx>(rng.relativeT<Tx>(baseIndex + nClass, minVal, maxVal)));
            const Tx tValue = (xTad[nClass * xDimAstride] - unifornLog);
            if (tValue > Max) {
              Max = tValue;
              arg = nClass;
            }
          }
        }
      }
    });
    rng.rewindH(steps);
  }
}

void fillRandomMultiNomial(LaunchContext* context, graph::RandomGenerator& rng, NDArray& input, NDArray& output,
                           const sd::LongType numOfSamples, const int dimC) {
  BUILD_DOUBLE_SELECTOR(input.dataType(), output.dataType(), fillRandomMultiNomial_,
                        (context, rng, input, output, numOfSamples, dimC), SD_FLOAT_TYPES, SD_INDEXING_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif