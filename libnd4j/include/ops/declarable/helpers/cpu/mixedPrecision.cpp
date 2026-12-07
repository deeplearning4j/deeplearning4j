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
// @author Adam Gibson
// CPU implementations for mixed precision training helpers
//
// Every loop reads the elements in their own storage and runs its arithmetic in the DOUBLE_OR_FLOAT32
// accumulator over the storages it touches (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator
// cuda/mixedPrecision.cu takes -- and rounds to the destination storage once. A scale or a step is converted
// into that accumulator, never into the storage first. castAndScale multiplies by a host double and both
// backends do that product in double, whatever the input and output storage.
//

#include <ops/declarable/helpers/mixedPrecision.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <execution/Threads.h>
#include <helpers/LoopKind.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <type_traits>

namespace sd {
namespace detail {
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
namespace ops {
namespace helpers {

// Arrays shorter than this are scanned on the calling thread.
static constexpr sd::LongType kMixedPrecisionSequentialLength = 1024;

namespace {
template <typename Fn>
static void mpRunSpinOrParallel_(sd::LongType length, Fn&& fn) {
  if (length <= 8192) {
    if (length > 0) fn(0, length);
    return;
  }
  const sd::LongType envMax = std::max<sd::LongType>(1, static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads()));
  const sd::LongType physMax = std::min<sd::LongType>(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType length;
    int numTasks;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->length / c->numTasks;
    const sd::LongType rem = c->length % c->numTasks;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (length <= 65536) {
    const int numTasks = static_cast<int>(std::min<sd::LongType>({length, physMax, 8}));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, length, numTasks};
      if (sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  } else {
    const int numTasks = static_cast<int>(std::min<sd::LongType>(length, physMax));
    if (numTasks > 1) {
      SpinCtx ctx{&fn, length, numTasks};
      if (sd::detail::tryRunCpuWideSpinTasks(numTasks, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, length, 1, std::min<sd::LongType>(length, physMax));
}

static bool mpIsDenseC_(NDArray* arr) {
  return arr->ordering() == 'c' && shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(arr->shapeInfo()));
}
}  // namespace

// The scale converts into AccT, the accumulator over the storage T, and the product rounds to T once: a scale
// rounded to T first would be infinity for a HALF array and a scale of 65536, and subnormal or zero for a small one.
template <typename T>
static void scaleGradientsCpu_(NDArray* gradients, double scale) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const sd::LongType length = gradients->lengthOf();
  const AccT scaleAcc = static_cast<AccT>(scale);

  if (mpIsDenseC_(gradients)) {
    T* ptr = gradients->bufferAsT<T>();
    mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        ptr[i] = static_cast<T>(static_cast<AccT>(ptr[i]) * scaleAcc);
      }
    });
    return;
  }

  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; i++) {
      gradients->p(i, static_cast<T>(static_cast<AccT>(gradients->e<T>(i)) * scaleAcc));
    }
  });
}

void scaleGradients(sd::LaunchContext* context, NDArray* gradients, double scale) {
  if (gradients == nullptr || gradients->isEmpty()) {
    return;
  }

  BUILD_SINGLE_SELECTOR(gradients->dataType(), scaleGradientsCpu_, (gradients, scale), SD_FLOAT_TYPES);
}

template <typename T>
static bool hasInfOrNanCpu_(NDArray* arr) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const sd::LongType length = arr->lengthOf();
  const bool dense = mpIsDenseC_(arr);

  // For small arrays, just do sequential check
  if (length < kMixedPrecisionSequentialLength) {
    if (dense) {
      const T* ptr = arr->bufferAsT<T>();
      for (sd::LongType i = 0; i < length; i++) {
        if (!std::isfinite(static_cast<AccT>(ptr[i]))) return true;
      }
      return false;
    }
    for (sd::LongType i = 0; i < length; i++) {
      if (!std::isfinite(static_cast<AccT>(arr->e<T>(i)))) return true;
    }
    return false;
  }

  // For larger arrays, use parallel check; a flag any thread can raise
  std::atomic<bool> foundBad(false);
  if (dense) {
    const T* ptr = arr->bufferAsT<T>();
    mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType blk = start; blk < stop; blk += 256) {
        if (foundBad.load(std::memory_order_relaxed)) return;
        const sd::LongType end = std::min<sd::LongType>(blk + 256, stop);
        for (sd::LongType i = blk; i < end; ++i) {
          if (!std::isfinite(static_cast<AccT>(ptr[i]))) {
            foundBad.store(true, std::memory_order_relaxed);
            return;
          }
        }
      }
    });
    return foundBad.load(std::memory_order_relaxed);
  }
  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType blk = start; blk < stop; blk += 256) {
      if (foundBad.load(std::memory_order_relaxed)) return;
      const sd::LongType end = std::min<sd::LongType>(blk + 256, stop);
      for (sd::LongType i = blk; i < end; ++i) {
        if (!std::isfinite(static_cast<AccT>(arr->e<T>(i)))) {
          foundBad.store(true, std::memory_order_relaxed);
          return;
        }
      }
    }
  });
  return foundBad.load(std::memory_order_relaxed);
}

bool hasInfOrNan(sd::LaunchContext* context, const NDArray* arr) {
  auto arrNonConst = const_cast<NDArray*>(arr);
  if (arr == nullptr || arrNonConst->isEmpty()) {
    return false;  // Empty arrays are considered valid
  }

  BUILD_SINGLE_SELECTOR(arrNonConst->dataType(), return hasInfOrNanCpu_, (arrNonConst), SD_FLOAT_TYPES);
}

// The product with the host double scale is taken in double, as cuda/mixedPrecision.cu's castAndScaleKernel
// does, and rounded to the output's storage once -- also when the input and the output share a storage, whose
// own type would otherwise round the scale before the product.
template <typename S>
static void castAndScaleCpu_(NDArray* input, NDArray* output, double scale) {
  const sd::LongType length = input->lengthOf();
  if (mpIsDenseC_(input) && mpIsDenseC_(output)) {
    const S* inPtr = input->bufferAsT<S>();
    if (output->dataType() == DataType::FLOAT32) {
      float* outPtr = output->bufferAsT<float>();
      mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          outPtr[i] = static_cast<float>(static_cast<double>(inPtr[i]) * scale);
        }
      });
      return;
    } else if (output->dataType() == DataType::DOUBLE) {
      double* outPtr = output->bufferAsT<double>();
      mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          outPtr[i] = static_cast<double>(inPtr[i]) * scale;
        }
      });
      return;
    } else if (output->dataType() == DataType::HALF) {
      float16* outPtr = output->bufferAsT<float16>();
      mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          outPtr[i] = static_cast<float16>(static_cast<double>(inPtr[i]) * scale);
        }
      });
      return;
    } else if (output->dataType() == DataType::BFLOAT16) {
      bfloat16* outPtr = output->bufferAsT<bfloat16>();
      mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          outPtr[i] = static_cast<bfloat16>(static_cast<double>(inPtr[i]) * scale);
        }
      });
      return;
    }
  }
  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; i++) {
      output->p(i, static_cast<double>(input->e<S>(i)) * scale);
    }
  });
}

void castAndScale(sd::LaunchContext* context, const NDArray* input,
                  NDArray* output, double scale) {
  if (input == nullptr || output == nullptr) {
    return;
  }

  auto inputNonConst = const_cast<NDArray*>(input);
  if (inputNonConst->isEmpty()) {
    return;
  }

  // Fast path: same type and no scaling needed
  if (inputNonConst->dataType() == output->dataType() && scale == 1.0) {
    output->assign(inputNonConst);
    return;
  }

  // Cast and scale
  BUILD_SINGLE_SELECTOR(inputNonConst->dataType(), castAndScaleCpu_, (inputNonConst, output, scale),
                        SD_NUMERIC_TYPES);
}

// Divides every element by the loss scale in the accumulator and rounds it to the storage T; an element whose
// stored result is inf or nan is not written back and reports an overflow.
template <typename T>
static bool unscaleAndCheckCpu_(NDArray* gradients, double lossScale) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const sd::LongType length = gradients->lengthOf();
  const AccT invScale = static_cast<AccT>(1.0 / lossScale);
  const bool dense = mpIsDenseC_(gradients);

  // Sequential for small arrays
  if (length < kMixedPrecisionSequentialLength) {
    if (dense) {
      T* ptr = gradients->bufferAsT<T>();
      for (sd::LongType i = 0; i < length; i++) {
        const T scaled = static_cast<T>(static_cast<AccT>(ptr[i]) * invScale);
        if (!std::isfinite(static_cast<AccT>(scaled))) {
          return false;
        }
        ptr[i] = scaled;
      }
      return true;
    }
    for (sd::LongType i = 0; i < length; i++) {
      const T scaled = static_cast<T>(static_cast<AccT>(gradients->e<T>(i)) * invScale);
      if (!std::isfinite(static_cast<AccT>(scaled))) {
        return false;
      }
      gradients->p(i, scaled);
    }
    return true;
  }

  // Unscale and check in one pass
  std::atomic<bool> allFinite(true);
  if (dense) {
    T* ptr = gradients->bufferAsT<T>();
    mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType blk = start; blk < stop; blk += 256) {
        if (!allFinite.load(std::memory_order_relaxed)) return;
        const sd::LongType end = std::min<sd::LongType>(blk + 256, stop);
        for (sd::LongType i = blk; i < end; ++i) {
          const T scaled = static_cast<T>(static_cast<AccT>(ptr[i]) * invScale);
          if (!std::isfinite(static_cast<AccT>(scaled))) {
            allFinite.store(false, std::memory_order_relaxed);
            return;
          }
          ptr[i] = scaled;
        }
      }
    });
    return allFinite.load(std::memory_order_relaxed);
  }
  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType blk = start; blk < stop; blk += 256) {
      if (!allFinite.load(std::memory_order_relaxed)) return;
      const sd::LongType end = std::min<sd::LongType>(blk + 256, stop);
      for (sd::LongType i = blk; i < end; ++i) {
        const T scaled = static_cast<T>(static_cast<AccT>(gradients->e<T>(i)) * invScale);
        if (!std::isfinite(static_cast<AccT>(scaled))) {
          allFinite.store(false, std::memory_order_relaxed);
          return;
        }
        gradients->p(i, scaled);
      }
    }
  });
  return allFinite.load(std::memory_order_relaxed);
}

bool unscaleGradientsAndCheck(sd::LaunchContext* context, NDArray* gradients,
                               double lossScale) {
  if (gradients == nullptr || gradients->isEmpty()) {
    return true;  // Empty gradients are valid
  }

  if (lossScale == 1.0) {
    // No scaling needed, just check for overflow
    return !hasInfOrNan(context, gradients);
  }

  BUILD_SINGLE_SELECTOR(gradients->dataType(), return unscaleAndCheckCpu_, (gradients, lossScale), SD_FLOAT_TYPES);
}

// w = w - lr * (g / lossScale) = w - (lr/lossScale) * g, in the accumulator over the weight and gradient storage
template <typename M, typename G>
static void updateMasterWeightCpu_(NDArray* masterWeight, NDArray* gradient, double learningRate, double lossScale) {
  using AccT = kernelspec::DoubleOrFloat32AccT<M, G>;
  const sd::LongType length = masterWeight->lengthOf();
  const AccT scaledLr = static_cast<AccT>(learningRate / lossScale);

  if (mpIsDenseC_(masterWeight) && mpIsDenseC_(gradient)) {
    M* wPtr = masterWeight->bufferAsT<M>();
    const G* gPtr = gradient->bufferAsT<G>();
    mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        wPtr[i] = static_cast<M>(static_cast<AccT>(wPtr[i]) - scaledLr * static_cast<AccT>(gPtr[i]));
      }
    });
    return;
  }

  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; i++) {
      const AccT w = static_cast<AccT>(masterWeight->e<M>(i));
      const AccT g = static_cast<AccT>(gradient->e<G>(i));
      masterWeight->p(i, static_cast<M>(w - scaledLr * g));
    }
  });
}

void updateMasterWeight(sd::LaunchContext* context, NDArray* masterWeight,
                        const NDArray* gradient, double learningRate,
                        double lossScale) {
  if (masterWeight == nullptr || gradient == nullptr) {
    return;
  }

  auto gradientNonConst = const_cast<NDArray*>(gradient);
  if (masterWeight->isEmpty() || gradientNonConst->isEmpty()) {
    return;
  }

  BUILD_DOUBLE_SELECTOR(masterWeight->dataType(), gradientNonConst->dataType(), updateMasterWeightCpu_,
                        (masterWeight, gradientNonConst, learningRate, lossScale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

template <typename S, typename D>
static void syncMasterToComputeCpu_(NDArray* masterWeight, NDArray* computeWeight) {
  const sd::LongType length = masterWeight->lengthOf();

  if (mpIsDenseC_(masterWeight) && mpIsDenseC_(computeWeight)) {
    const S* src = masterWeight->bufferAsT<S>();
    D* dst = computeWeight->bufferAsT<D>();
    mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
      for (sd::LongType i = start; i < stop; ++i) {
        dst[i] = static_cast<D>(src[i]);
      }
    });
    return;
  }

  mpRunSpinOrParallel_(length, [&](sd::LongType start, sd::LongType stop) {
    for (sd::LongType i = start; i < stop; i++) {
      computeWeight->p(i, static_cast<D>(masterWeight->e<S>(i)));
    }
  });
}

void syncMasterToCompute(sd::LaunchContext* context, const NDArray* masterWeight,
                         NDArray* computeWeight) {
  if (masterWeight == nullptr || computeWeight == nullptr) {
    return;
  }

  auto masterNonConst = const_cast<NDArray*>(masterWeight);
  if (masterNonConst->isEmpty()) {
    return;
  }

  // If same type, just assign
  if (masterNonConst->dataType() == computeWeight->dataType()) {
    computeWeight->assign(masterNonConst);
    return;
  }

  // Different types - need to cast
  BUILD_DOUBLE_SELECTOR(masterNonConst->dataType(), computeWeight->dataType(), syncMasterToComputeCpu_,
                        (masterNonConst, computeWeight), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
