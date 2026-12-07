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
//
// Host implementation of the dropout family. The contract (RNG indexing, noise-shape mapping, binary
// mask, unscaled output, alpha affine map and the exact gradients) lives in helpers/dropout.h and is
// shared verbatim with helpers/cuda/dropout.cu, so both backends draw the same mask for the same seed.
//
// Every operand is addressed through its own shape/strides from bufferAsT() (already shifted to the
// view base): logical C-order index -> coordinates -> per-operand strided offset. The linear shortcut
// (offset == logical index) is taken only when every operand is PROVEN a gap-free c-run by
// shape::strideDescendingCAscendingF plus c order, and only when no noise shape needs the coordinates.
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/dropout.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>

#if NOT_EXCLUDED(OP_dropout)
namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

namespace {

template <typename Fn>
void dropoutRunSpinOrParallel_(LongType total, size_t totalBytes, LongType inlineMax, Fn&& fn) {
  if (total <= 0) return;
  if (total <= inlineMax || totalBytes <= 32768) {
    fn(0, total);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 524288) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {total, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {total, static_cast<LongType>(cap),
         std::max<LongType>(2, static_cast<LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, total, 1, std::min<LongType>(total, physMax));
}

template <typename T, typename AccT, bool AlphaMode, bool HasMask>
void dropoutForwardDenseRun_(const T* x, T* z, T* m, const graph::RandomGenerator& baseRng, double keepProb,
                             AccT a, AccT b, T dropped, LongType start, LongType stop) {
  graph::RandomGenerator rng = baseRng;
  const T one = static_cast<T>(1);
  const T zero = static_cast<T>(0);
  for (LongType linear = start; linear < stop; ++linear) {
    const bool keep = dropoutKeep(rng, linear, keepProb);
    const T xValue = x[linear];
    if (AlphaMode) {
      z[linear] = keep ? static_cast<T>(a * static_cast<AccT>(xValue) + b) : dropped;
    } else {
      z[linear] = keep ? xValue : dropped;
    }
    if (HasMask) {
      m[linear] = keep ? one : zero;
    }
  }
}

}  // namespace

// offset == logical C-order linear index for every element of this array.
static bool dropoutCLinear(NDArray* array) {
  if (array == nullptr) return true;
  LongType* shapeInfo = array->shapeInfo();
  if (!shape::strideDescendingCAscendingF(shapeInfo)) return false;
  return shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c';
}

template <typename T>
static void dropoutForward_(NDArray* input, NDArray* output, NDArray* mask, const DropoutNoiseShape& noise,
                            const graph::RandomGenerator& baseRng, double keepProb, bool alphaMode, double alpha,
                            double beta, double alphaPrime) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType length = input->lengthOf();
  if (length == 0) return;
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  T* m = mask != nullptr ? mask->bufferAsT<T>() : nullptr;

  const bool dense = dropoutCLinear(input) && dropoutCLinear(output) && dropoutCLinear(mask);
  const bool needCoords = !dense || noise.rank != 0;

  const AccT a = static_cast<AccT>(alpha);
  const AccT b = static_cast<AccT>(beta);
  const T dropped = alphaMode ? static_cast<T>(a * static_cast<AccT>(alphaPrime) + b) : static_cast<T>(0);
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(T) * (m != nullptr ? 3 : 2);

  if (!needCoords) {
    dropoutRunSpinOrParallel_(length, totalBytes, 2048, [=](LongType start, LongType stop) {
      if (alphaMode) {
        if (m != nullptr) {
          dropoutForwardDenseRun_<T, AccT, true, true>(x, z, m, baseRng, keepProb, a, b, dropped, start, stop);
        } else {
          dropoutForwardDenseRun_<T, AccT, true, false>(x, z, m, baseRng, keepProb, a, b, dropped, start, stop);
        }
      } else {
        if (m != nullptr) {
          dropoutForwardDenseRun_<T, AccT, false, true>(x, z, m, baseRng, keepProb, a, b, dropped, start, stop);
        } else {
          dropoutForwardDenseRun_<T, AccT, false, false>(x, z, m, baseRng, keepProb, a, b, dropped, start, stop);
        }
      }
    });
    return;
  }

  const int rank = input->rankOf();
  const LongType* shapeOf = input->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* zStrides = output->stridesOf();
  const LongType* mStrides = mask != nullptr ? mask->stridesOf() : nullptr;

  dropoutRunSpinOrParallel_(length, totalBytes, 2048, [=](LongType start, LongType stop) {
    graph::RandomGenerator rng = baseRng;
    LongType coords[SD_MAX_RANK];
    for (LongType linear = start; linear < stop; ++linear) {
      LongType xOffset = linear, zOffset = linear, mOffset = linear;
      INDEX2COORDS(linear, rank, shapeOf, coords);
      if (!dense) {
        COORDS2INDEX(rank, xStrides, coords, xOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
      }
      const bool keep = dropoutKeep(rng, dropoutNoiseIndex(noise, rank, coords, linear), keepProb);
      // read before write: input and output may alias (in-place dropout)
      const T xValue = x[xOffset];
      if (keep)
        z[zOffset] = alphaMode ? static_cast<T>(a * static_cast<AccT>(xValue) + b) : xValue;
      else
        z[zOffset] = dropped;
      if (m != nullptr) m[mOffset] = keep ? static_cast<T>(1) : static_cast<T>(0);
    }
  });
}

// gradIn = scale * gradOut * mask (mask == nullptr: scale * gradOut). scale == 1 is exact.
template <typename T>
static void dropoutGrad_(NDArray* gradOut, NDArray* mask, NDArray* gradIn, double scale) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType length = gradIn->lengthOf();
  if (length == 0) return;
  const T* g = gradOut->bufferAsT<T>();
  const T* m = mask != nullptr ? mask->bufferAsT<T>() : nullptr;
  T* z = gradIn->bufferAsT<T>();

  const bool dense = dropoutCLinear(gradOut) && dropoutCLinear(mask) && dropoutCLinear(gradIn);
  const AccT s = static_cast<AccT>(scale);
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(T) * (m != nullptr ? 3 : 2);

  if (dense) {
    dropoutRunSpinOrParallel_(length, totalBytes, 4096, [=](LongType start, LongType stop) {
      if (m != nullptr) {
        for (LongType linear = start; linear < stop; ++linear) {
          const AccT value = (s * static_cast<AccT>(g[linear])) * static_cast<AccT>(m[linear]);
          z[linear] = static_cast<T>(value);
        }
      } else {
        for (LongType linear = start; linear < stop; ++linear) {
          z[linear] = static_cast<T>(s * static_cast<AccT>(g[linear]));
        }
      }
    });
    return;
  }

  const int rank = gradIn->rankOf();
  const LongType* shapeOf = gradIn->shapeOf();
  const LongType* gStrides = gradOut->stridesOf();
  const LongType* mStrides = mask != nullptr ? mask->stridesOf() : nullptr;
  const LongType* zStrides = gradIn->stridesOf();

  dropoutRunSpinOrParallel_(length, totalBytes, 4096, [=](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK];
    for (LongType linear = start; linear < stop; ++linear) {
      LongType gOffset = linear, mOffset = linear, zOffset = linear;
      INDEX2COORDS(linear, rank, shapeOf, coords);
      COORDS2INDEX(rank, gStrides, coords, gOffset);
      COORDS2INDEX(rank, zStrides, coords, zOffset);
      if (m != nullptr) COORDS2INDEX(rank, mStrides, coords, mOffset);
      AccT value = s * static_cast<AccT>(g[gOffset]);
      if (m != nullptr) value *= static_cast<AccT>(m[mOffset]);
      z[zOffset] = static_cast<T>(value);
    }
  });
}

// The stream a call draws (helpers/dropout.h): fixed by a nonzero seed, otherwise the context generator's node.
static graph::RandomGenerator dropoutStream(LongType seed, graph::RandomGenerator& rng) {
  return graph::RandomGenerator(DROPOUT_ROOT_SEED, seed != 0 ? seed : rng.nodeState());
}

void dropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                    const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng, double keepProb) {
  if (input->lengthOf() == 0) return;
  const graph::RandomGenerator stream = dropoutStream(seed, rng);
  NDArray::preparePrimaryUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (input, output, mask, noise, stream, keepProb, false, 1.0, 0.0, 0.0), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output, mask}, {input});
  if (seed == 0) rng.rewindH(static_cast<uint64_t>(input->lengthOf()));
}

void alphaDropOutFunctor(LaunchContext* context, NDArray* input, NDArray* output, NDArray* mask,
                         const DropoutNoiseShape& noise, LongType seed, graph::RandomGenerator& rng, double keepProb,
                         double alpha, double beta, double alphaPrime) {
  if (input->lengthOf() == 0) return;
  const graph::RandomGenerator stream = dropoutStream(seed, rng);
  NDArray::preparePrimaryUse({output, mask}, {input});
  BUILD_SINGLE_SELECTOR(input->dataType(), dropoutForward_,
                        (input, output, mask, noise, stream, keepProb, true, alpha, beta, alphaPrime), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output, mask}, {input});
  if (seed == 0) rng.rewindH(static_cast<uint64_t>(input->lengthOf()));
}

void dropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::preparePrimaryUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (gradOut, mask, gradIn, 1.0), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradIn}, {gradOut, mask});
}

void alphaDropOutFunctorBP(LaunchContext* context, NDArray* gradOut, NDArray* mask, NDArray* gradIn, double alpha) {
  if (gradIn->lengthOf() == 0) return;
  NDArray::preparePrimaryUse({gradIn}, {gradOut, mask});
  BUILD_SINGLE_SELECTOR(gradIn->dataType(), dropoutGrad_, (gradOut, mask, gradIn, alpha), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({gradIn}, {gradOut, mask});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
