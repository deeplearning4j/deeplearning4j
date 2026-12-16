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

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_smooth_quant) || NOT_EXCLUDED(OP_fused_norm_quantize)
#include <ops/declarable/helpers/symmetric_quant.h>
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <types/bfloat16.h>
#include <types/float16.h>

#include <algorithm>
#include <string>
#include <type_traits>
#include <vector>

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
static inline bool sqIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}

template <typename Fn>
static void sqRunSpinOrParallel_(LongType workItems, LongType totalElems, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalElems <= 8192) {
    fn(0, workItems);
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
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {workItems, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, workItems, 1, std::min<LongType>(workItems, physMax));
}
}  // namespace

// Direct-write CPU quantization into target storage type Z (eliminates AccT staging allocation
// and NDArray::assign second pass for standard signed-integer and floating target dtypes).
template <typename X, typename S, typename Z, typename Grid, typename AccT>
static void symmetricQuantizeDirectCpu_(NDArray* input, NDArray* scale, NDArray* quantized, AccT bound) {
  NDArray::preparePrimaryUse({quantized}, {input, scale});
  const X* x = input->bufferAsT<X>();
  const S* s = scale->bufferAsT<S>();
  Z* z = quantized->bufferAsT<Z>();
  const LongType len = input->lengthOf();
  const int rank = input->rankOf();
  const int scaleRank = scale->rankOf();
  const LongType* shapeOf = input->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* zStrides = quantized->stridesOf();
  const LongType* sShape = scale->shapeOf();
  const LongType* sStrides = scale->stridesOf();

  const bool denseX = sqIsDenseC_(input);
  const bool denseZ = sqIsDenseC_(quantized);
  const bool denseS = sqIsDenseC_(scale);
  if (denseX && denseZ && scale->lengthOf() == 1) {
    const AccT s0 = static_cast<AccT>(s[0]);
    sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        z[i] = static_cast<Z>(symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[i]), s0, bound));
      }
    });
  } else if (denseX && denseZ && denseS && rank >= 1 && scaleRank == 1 && sShape[0] == shapeOf[rank - 1]) {
    const LongType cols = shapeOf[rank - 1];
    const LongType rows = len / cols;
    sqRunSpinOrParallel_(rows, len, [=](LongType start, LongType stop) {
      for (LongType r = start; r < stop; ++r) {
        const X* xRow = x + r * cols;
        Z* zRow = z + r * cols;
        for (LongType c = 0; c < cols; ++c) {
          zRow[c] =
              static_cast<Z>(symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(xRow[c]), static_cast<AccT>(s[c]), bound));
        }
      }
    });
  } else if (denseX && denseZ && denseS && rank >= 1 && scaleRank == rank && sShape[rank - 1] == 1) {
    bool perRowMatch = true;
    for (int d = 0; d < rank - 1; ++d) {
      if (sShape[d] != shapeOf[d]) {
        perRowMatch = false;
        break;
      }
    }
    if (perRowMatch && shapeOf[rank - 1] > 0) {
      const LongType cols = shapeOf[rank - 1];
      const LongType rows = len / cols;
      sqRunSpinOrParallel_(rows, len, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
          const AccT sr = static_cast<AccT>(s[r]);
          const X* xRow = x + r * cols;
          Z* zRow = z + r * cols;
          for (LongType c = 0; c < cols; ++c) {
            zRow[c] = static_cast<Z>(symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(xRow[c]), sr, bound));
          }
        }
      });
    } else {
      sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
        LongType coords[SD_MAX_RANK];
        for (LongType linear = start; linear < stop; ++linear) {
          INDEX2COORDS(linear, rank, shapeOf, coords);
          const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
          z[linear] = static_cast<Z>(
              symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[linear]), static_cast<AccT>(s[sOffset]), bound));
        }
      });
    }
  } else {
    sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType linear = start; linear < stop; ++linear) {
        INDEX2COORDS(linear, rank, shapeOf, coords);
        LongType xOffset = 0, zOffset = 0;
        COORDS2INDEX(rank, xStrides, coords, xOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
        z[zOffset] = static_cast<Z>(
            symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[xOffset]), static_cast<AccT>(s[sOffset]), bound));
      }
    });
  }
  NDArray::registerPrimaryUse({quantized}, {input, scale});
}

// Quantized values write directly into quantized for standard signed-integer and floating target
// types (eliminating AccT staging allocation and assign); exotic targets fall back to staging.
template <typename X, typename S, typename Grid, typename AccT>
static void symmetricQuantizeIn_(Grid, LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized,
                                 AccT bound) {
  switch (quantized->dataType()) {
    case DataType::INT8:
      symmetricQuantizeDirectCpu_<X, S, int8_t, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::INT16:
      symmetricQuantizeDirectCpu_<X, S, int16_t, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::INT32:
      symmetricQuantizeDirectCpu_<X, S, int32_t, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::INT64:
      symmetricQuantizeDirectCpu_<X, S, LongType, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::FLOAT32:
      symmetricQuantizeDirectCpu_<X, S, float, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::DOUBLE:
      symmetricQuantizeDirectCpu_<X, S, double, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::HALF:
      symmetricQuantizeDirectCpu_<X, S, float16, Grid, AccT>(input, scale, quantized, bound);
      return;
    case DataType::BFLOAT16:
      symmetricQuantizeDirectCpu_<X, S, bfloat16, Grid, AccT>(input, scale, quantized, bound);
      return;
    default:
      break;
  }

  std::vector<LongType> shape(input->shapeOf(), input->shapeOf() + input->rankOf());
  NDArray staging('c', shape, DataTypeUtils::fromT<AccT>(), context);
  NDArray::preparePrimaryUse({&staging}, {input, scale});
  const X* x = input->bufferAsT<X>();
  const S* s = scale->bufferAsT<S>();
  AccT* z = staging.bufferAsT<AccT>();
  const LongType len = input->lengthOf();
  const int rank = input->rankOf();
  const int scaleRank = scale->rankOf();
  const LongType* shapeOf = input->shapeOf();
  const LongType* xStrides = input->stridesOf();
  const LongType* zStrides = staging.stridesOf();
  const LongType* sShape = scale->shapeOf();
  const LongType* sStrides = scale->stridesOf();

  const bool denseX = sqIsDenseC_(input);
  const bool denseS = sqIsDenseC_(scale);
  if (denseX && scale->lengthOf() == 1) {
    const AccT s0 = static_cast<AccT>(s[0]);
    sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        z[i] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[i]), s0, bound);
      }
    });
  } else if (denseX && denseS && rank >= 1 && scaleRank == 1 && sShape[0] == shapeOf[rank - 1]) {
    const LongType cols = shapeOf[rank - 1];
    const LongType rows = len / cols;
    sqRunSpinOrParallel_(rows, len, [=](LongType start, LongType stop) {
      for (LongType r = start; r < stop; ++r) {
        const X* xRow = x + r * cols;
        AccT* zRow = z + r * cols;
        for (LongType c = 0; c < cols; ++c) {
          zRow[c] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(xRow[c]), static_cast<AccT>(s[c]), bound);
        }
      }
    });
  } else if (denseX && denseS && rank >= 1 && scaleRank == rank && sShape[rank - 1] == 1) {
    // Common per-token / per-row scale: [..., 1] matching leading dims of input.
    bool perRowMatch = true;
    for (int d = 0; d < rank - 1; ++d) {
      if (sShape[d] != shapeOf[d]) {
        perRowMatch = false;
        break;
      }
    }
    if (perRowMatch && shapeOf[rank - 1] > 0) {
      const LongType cols = shapeOf[rank - 1];
      const LongType rows = len / cols;
      sqRunSpinOrParallel_(rows, len, [=](LongType start, LongType stop) {
        for (LongType r = start; r < stop; ++r) {
          const AccT sr = static_cast<AccT>(s[r]);
          const X* xRow = x + r * cols;
          AccT* zRow = z + r * cols;
          for (LongType c = 0; c < cols; ++c) {
            zRow[c] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(xRow[c]), sr, bound);
          }
        }
      });
    } else {
      sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
        LongType coords[SD_MAX_RANK];
        for (LongType linear = start; linear < stop; ++linear) {
          INDEX2COORDS(linear, rank, shapeOf, coords);
          const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
          z[linear] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[linear]), static_cast<AccT>(s[sOffset]), bound);
        }
      });
    }
  } else {
    sqRunSpinOrParallel_(len, len, [=](LongType start, LongType stop) {
      LongType coords[SD_MAX_RANK];
      for (LongType linear = start; linear < stop; ++linear) {
        INDEX2COORDS(linear, rank, shapeOf, coords);
        LongType xOffset = 0, zOffset = 0;
        COORDS2INDEX(rank, xStrides, coords, xOffset);
        COORDS2INDEX(rank, zStrides, coords, zOffset);
        const LongType sOffset = symmetricScaleOffset(coords, rank, sShape, sStrides, scaleRank);
        z[zOffset] = symmetricQuantizeValue<Grid, AccT>(static_cast<AccT>(x[xOffset]), static_cast<AccT>(s[sOffset]),
                                                        bound);
      }
    });
  }
  NDArray::registerPrimaryUse({&staging}, {input, scale});
  quantized->assign(&staging);
}

// AccT is symmetricGridAccumulator's choice (symmetric_grid_bound.h): the input's aggregate type when it holds the
// codes' qmax exactly -- the same instantiation and the same bound as before that selection existed -- else DOUBLE.
template <typename X, typename S, typename Grid>
static void symmetricQuantize_(Grid grid, LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized) {
  using AggT = typename simdOps::AggregateType<X>::type;
  DataType accumulator = DataType::UNKNOWN;
  double bound = 0.0;
  const std::string defect =
      symmetricGridAccumulator(quantized->dataType(), DataTypeUtils::fromT<AggT>(), accumulator, bound);
  if (!defect.empty()) THROW_EXCEPTION(defect.c_str());
  if (accumulator == DataType::DOUBLE)
    symmetricQuantizeIn_<X, S, Grid, double>(grid, context, input, scale, quantized, bound);
  else
    symmetricQuantizeIn_<X, S, Grid, AggT>(grid, context, input, scale, quantized, static_cast<AggT>(bound));
}

void symmetricQuantize(LaunchContext* context, NDArray* input, NDArray* scale, NDArray* quantized) {
  symmetricQuantizeCheck(input, scale, quantized);
  if (input->isEmpty()) return;
  if (DataTypeUtils::isZ(quantized->dataType())) {
    BUILD_DOUBLE_SELECTOR(input->dataType(), scale->dataType(), symmetricQuantize_,
                          (SymmetricIntegerGrid{}, context, input, scale, quantized), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  } else {
    BUILD_DOUBLE_SELECTOR(input->dataType(), scale->dataType(), symmetricQuantize_,
                          (SymmetricFloatingGrid{}, context, input, scale, quantized), SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
