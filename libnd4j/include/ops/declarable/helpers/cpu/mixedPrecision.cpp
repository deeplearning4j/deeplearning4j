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
#include <system/type_boilerplate.h>

#include <atomic>
#include <cmath>

namespace sd {
namespace ops {
namespace helpers {

// Arrays shorter than this are scanned on the calling thread.
static constexpr sd::LongType kMixedPrecisionSequentialLength = 1024;

// The scale converts into AccT, the accumulator over the storage T, and the product rounds to T once: a scale
// rounded to T first would be infinity for a HALF array and a scale of 65536, and subnormal or zero for a small one.
template <typename T>
static void scaleGradientsCpu_(NDArray* gradients, double scale) {
  using AccT = kernelspec::DoubleOrFloat32AccT<T>;
  const sd::LongType length = gradients->lengthOf();
  const AccT scaleAcc = static_cast<AccT>(scale);

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      gradients->p(i, static_cast<T>(static_cast<AccT>(gradients->e<T>(i)) * scaleAcc));
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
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

  // For small arrays, just do sequential check
  if (length < kMixedPrecisionSequentialLength) {
    for (sd::LongType i = 0; i < length; i++) {
      if (!std::isfinite(static_cast<AccT>(arr->e<T>(i)))) return true;
    }
    return false;
  }

  // For larger arrays, use parallel check; a flag any thread can raise
  std::atomic<bool> foundBad(false);
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop && !foundBad.load(); i++) {
      if (!std::isfinite(static_cast<AccT>(arr->e<T>(i)))) {
        foundBad.store(true);
      }
    }
  };
  samediff::Threads::parallel_for(func, 0, length);
  return foundBad.load();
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
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      output->p(i, static_cast<double>(input->e<S>(i)) * scale);
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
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

  // Sequential for small arrays
  if (length < kMixedPrecisionSequentialLength) {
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
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop && allFinite.load(); i++) {
      const T scaled = static_cast<T>(static_cast<AccT>(gradients->e<T>(i)) * invScale);
      if (!std::isfinite(static_cast<AccT>(scaled))) {
        allFinite.store(false);
      } else {
        gradients->p(i, scaled);
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
  return allFinite.load();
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

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      const AccT w = static_cast<AccT>(masterWeight->e<M>(i));
      const AccT g = static_cast<AccT>(gradient->e<G>(i));
      masterWeight->p(i, static_cast<M>(w - scaledLr * g));
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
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

  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) {
      computeWeight->p(i, static_cast<D>(masterWeight->e<S>(i)));
    }
  };

  samediff::Threads::parallel_for(func, 0, length);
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
