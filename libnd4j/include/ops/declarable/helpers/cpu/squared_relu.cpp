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
// Squared ReLU CPU implementation
// Forward:  out = max(0, x)^2
// Backward: dIn = dOut * 2 * x * (x > 0)
//

#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/squared_relu.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>

#if NOT_EXCLUDED(OP_squared_relu)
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

inline bool squaredReluDenseC_(NDArray* arr) {
  return shape::strideDescendingCAscendingF(arr->shapeInfo()) &&
         (arr->rankOf() <= 1 || arr->ordering() == 'c');
}

inline bool squaredReluSameDenseLayout_(NDArray* a, NDArray* b) {
  if (squaredReluDenseC_(a) && squaredReluDenseC_(b)) return true;
  return shape::strideDescendingCAscendingF(a->shapeInfo()) &&
         shape::strideDescendingCAscendingF(b->shapeInfo()) &&
         a->ordering() == b->ordering() &&
         shape::equalsSoft(a->shapeInfo(), b->shapeInfo());
}

template <typename Fn>
void squaredReluRunSpinOrParallel_(sd::LongType total, size_t totalBytes, Fn&& fn) {
  if (total <= 0) return;
  if (total <= 4096 || totalBytes <= 32768) {
    fn(0, total);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    sd::LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const sd::LongType base = c->total / c->workers;
    const sd::LongType rem = c->total % c->workers;
    const sd::LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const sd::LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) (*c->fn)(st, en);
  };
  if (totalBytes <= 524288) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {total, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {total, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, total, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, total, 1, std::min<sd::LongType>(total, physMax));
}

}  // namespace

template <typename T>
static void squaredRelu_(NDArray* input, NDArray* output) {
  const auto length = input->lengthOf();
  if (length == 0) return;
  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(T) * 2;

  if (squaredReluSameDenseLayout_(input, output)) {
    squaredReluRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      const T zero = static_cast<T>(0);
      for (sd::LongType i = start; i < stop; ++i) {
        const T val = x[i];
        const T relu = val > zero ? val : zero;
        z[i] = relu * relu;
      }
    });
    return;
  }

  const auto xRank = input->rankOf();
  const auto zRank = output->rankOf();
  const auto xShape = input->shapeOf();
  const auto zShape = output->shapeOf();
  const auto xStrides = input->stridesOf();
  const auto zStrides = output->stridesOf();

  squaredReluRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    const T zero = static_cast<T>(0);
    sd::LongType xCoords[SD_MAX_RANK] = {};
    sd::LongType zCoords[SD_MAX_RANK] = {};
    for (sd::LongType i = start; i < stop; ++i) {
      sd::LongType xOffset = 0;
      sd::LongType zOffset = 0;

      INDEX2COORDS(i, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStrides, xCoords, xOffset);

      INDEX2COORDS(i, zRank, zShape, zCoords);
      COORDS2INDEX(zRank, zStrides, zCoords, zOffset);

      const T val = x[xOffset];
      const T relu = val > zero ? val : zero;
      z[zOffset] = relu * relu;
    }
  });
}

void squaredRelu(LaunchContext* context, NDArray* input, NDArray* output) {
  if (input->dataType() != output->dataType() || input->lengthOf() != output->lengthOf()) {
    THROW_EXCEPTION("squared_relu: output must have the input's data type and length");
  }
  NDArray::preparePrimaryUse({output}, {input});

  BUILD_SINGLE_SELECTOR(input->dataType(), squaredRelu_, (input, output), SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({output}, {input});
}

template <typename T>
static void squaredReluBp_(NDArray* input, NDArray* dLdO, NDArray* dLdI) {
  const auto length = input->lengthOf();
  if (length == 0) return;
  const T* x = input->bufferAsT<T>();
  const T* gradOut = dLdO->bufferAsT<T>();
  T* gradIn = dLdI->bufferAsT<T>();
  const bool goScalar = dLdO->isScalar();
  const size_t totalBytes = static_cast<size_t>(length) * sizeof(T) * (goScalar ? 2 : 3);

  if (goScalar && squaredReluSameDenseLayout_(input, dLdI)) {
    const T goVal = gradOut[0];
    squaredReluRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      const T zero = static_cast<T>(0);
      const T two = static_cast<T>(2);
      for (sd::LongType i = start; i < stop; ++i) {
        const T val = x[i];
        gradIn[i] = val > zero ? goVal * two * val : zero;
      }
    });
    return;
  }

  if (!goScalar && squaredReluSameDenseLayout_(input, dLdI) && squaredReluSameDenseLayout_(input, dLdO)) {
    squaredReluRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
      const T zero = static_cast<T>(0);
      const T two = static_cast<T>(2);
      for (sd::LongType i = start; i < stop; ++i) {
        const T val = x[i];
        gradIn[i] = val > zero ? gradOut[i] * two * val : zero;
      }
    });
    return;
  }

  const auto xRank = input->rankOf();
  // A scalar (rank-0) gradient applies to every element, as the CUDA helper's
  // elementwiseGrad and NDArray::applyPairwiseLambda take it.
  const auto goRank = dLdO->rankOf();
  const auto giRank = dLdI->rankOf();
  const auto xShape = input->shapeOf();
  const auto goShape = dLdO->shapeOf();
  const auto giShape = dLdI->shapeOf();
  const auto xStrides = input->stridesOf();
  const auto goStrides = dLdO->stridesOf();
  const auto giStrides = dLdI->stridesOf();

  squaredReluRunSpinOrParallel_(length, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    const T zero = static_cast<T>(0);
    const T two = static_cast<T>(2);
    sd::LongType xCoords[SD_MAX_RANK] = {};
    sd::LongType goCoords[SD_MAX_RANK] = {};
    sd::LongType giCoords[SD_MAX_RANK] = {};
    for (sd::LongType i = start; i < stop; ++i) {
      sd::LongType xOffset = 0;
      sd::LongType goOffset = 0;
      sd::LongType giOffset = 0;

      INDEX2COORDS(i, xRank, xShape, xCoords);
      COORDS2INDEX(xRank, xStrides, xCoords, xOffset);

      if (!goScalar) {
        INDEX2COORDS(i, goRank, goShape, goCoords);
        COORDS2INDEX(goRank, goStrides, goCoords, goOffset);
      }

      INDEX2COORDS(i, giRank, giShape, giCoords);
      COORDS2INDEX(giRank, giStrides, giCoords, giOffset);

      const T val = x[xOffset];
      // dIn = dOut * 2 * x * (x > 0)
      gradIn[giOffset] = val > zero ? gradOut[goOffset] * two * val : zero;
    }
  });
}

void squaredReluBp(LaunchContext* context, NDArray* input, NDArray* dLdO, NDArray* dLdI) {
  if (input->dataType() != dLdO->dataType() || input->dataType() != dLdI->dataType()) {
    THROW_EXCEPTION("squared_relu_bp: input, gradient and output must have the same data type");
  }
  if ((!dLdO->isScalar() && dLdO->lengthOf() != input->lengthOf()) || dLdI->lengthOf() != input->lengthOf()) {
    THROW_EXCEPTION("squared_relu_bp: gradient must be a scalar or of the input's length, output of the input's length");
  }
  NDArray::preparePrimaryUse({dLdI}, {input, dLdO});

  BUILD_SINGLE_SELECTOR(input->dataType(), squaredReluBp_, (input, dLdO, dLdI), SD_FLOAT_TYPES);

  NDArray::registerPrimaryUse({dLdI}, {input, dLdO});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
