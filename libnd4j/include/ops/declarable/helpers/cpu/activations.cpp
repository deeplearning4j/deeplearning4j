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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 19.04.2018
// @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <helpers/ShapeUtils.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/cpu/SoftmaxNumerics.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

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

inline bool actDenseC_(const sd::LongType* shapeInfo) {
  return shape::strideDescendingCAscendingF(const_cast<sd::LongType*>(shapeInfo)) &&
         (shape::rank(shapeInfo) <= 1 || shape::order(shapeInfo) == 'c');
}

template <typename Fn>
void actRunSpinOrParallel_(sd::LongType workItems, size_t totalBytes, Fn&& fn) {
  if (workItems <= 0) return;
  if (workItems <= 1 || totalBytes <= 65536) {
    fn(0, workItems);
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
  if (totalBytes <= 1048576) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 32768))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<sd::LongType>(
        {workItems, static_cast<sd::LongType>(cap),
         std::max<sd::LongType>(2, static_cast<sd::LongType>(totalBytes / 65536))}));
    if (workers > 1) {
      SpinCtx ctx{&fn, workItems, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto func = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(func, 0, workItems, 1, std::min<sd::LongType>(workItems, physMax));
}

// Detects whether right-aligned alpha has at most one non-unit axis in input coordinates;
// returns that input axis index (or -1 if alpha is all-1s/scalar, or -2 if multiple non-unit axes).
inline int preluSingleBroadcastAxis_(int rank, const sd::LongType* inShape, int alphaRank,
                                     const sd::LongType* alphaShape) {
  int foundAxis = -1;
  for (int d = 0; d < alphaRank; ++d) {
    if (alphaShape[d] != 1) {
      const int inAxis = d + rank - alphaRank;
      if (inAxis < 0 || inAxis >= rank || alphaShape[d] != inShape[inAxis]) return -2;
      if (foundAxis != -1) return -2;
      foundAxis = inAxis;
    }
  }
  return foundAxis;
}

}  // namespace

///////////////////////////////////////////////////////////////////
template <typename T>
void static _softMaxDerivForVector(sd::LaunchContext* context, const void* input, const sd::LongType* inShapeInfo,
                                   void* output) {
  const T* inBuff = reinterpret_cast<const T*>(input);
  T* outBuff = reinterpret_cast<T*>(output);

  T max = -DataTypeUtils::max<T>();
  T sum = static_cast<T>(0.);
  const sd::LongType length = shape::length(inShapeInfo);
  if (length <= 0) return;

  if (actDenseC_(inShapeInfo)) {
    for (sd::LongType i = 0; i < length; ++i) max = sd::math::sd_max(max, inBuff[i]);
    for (sd::LongType i = 0; i < length; ++i) {
      const T e = sd::math::sd_exp<T, T>(inBuff[i] - max);
      outBuff[i] = e;
      sum += e;
    }
    for (sd::LongType i = 0; i < length; ++i) {
      T p = outBuff[i] / sum;
      outBuff[i] = p * (1.f - p);
    }
    return;
  }

  const sd::LongType rank = shape::rank(inShapeInfo);
  const sd::LongType* shape = shape::shapeOf(inShapeInfo);
  const sd::LongType* stride = shape::stride(inShapeInfo);

  LongType coords[SD_MAX_RANK];
  LongType offset;

  // Find the maximum value in the vector
  for (sd::LongType i = 0; i < length; i++) {
    INDEX2COORDS(i, rank, shape, coords);
    COORDS2INDEX(rank, stride, coords, offset);
    max = sd::math::sd_max(max, inBuff[offset]);
  }

  // Calculate exponentials and sum
  for (sd::LongType i = 0; i < length; i++) {
    INDEX2COORDS(i, rank, shape, coords);
    COORDS2INDEX(rank, stride, coords, offset);
    outBuff[offset] = sd::math::sd_exp<T, T>(inBuff[offset] - max);
    sum += outBuff[offset];
  }

  // Compute softmax derivatives
  for (sd::LongType i = 0; i < length; i++) {
    INDEX2COORDS(i, rank, shape, coords);
    COORDS2INDEX(rank, stride, coords, offset);
    outBuff[offset] /= sum;
    outBuff[offset] *= (1.f - outBuff[offset]);  // derivative
  }
}

///////////////////////////////////////////////////////////////////
void softmaxDerivative(sd::LaunchContext* context, NDArray& input, NDArray& output, const int dimension) {
  const int rank = input.rankOf();
  sd::LongType temp;

  if (shape::isCommonVector(input.shapeInfo(), temp)) {
    BUILD_SINGLE_SELECTOR(input.dataType(), _softMaxDerivForVector,
                          (context, input.buffer(), input.shapeInfo(), output.buffer()), SD_FLOAT_TYPES);
  } else {
    std::vector<sd::LongType> dimVec = {dimension};
    auto maxAlongDim = const_cast<NDArray&>(input).reduceAlongDimension(reduce::Max, &dimVec, true);
    auto minus = (input - *maxAlongDim);
     minus->applyTransform(transform::Exp, &output);  // output contains exponents temporarily
    auto sumAlongDim = output.reduceAlongDimension(reduce::Sum, &dimVec, true);
    output /= *sumAlongDim;
    auto oneMinus = (1.f - output);
    output *= *oneMinus;  // derivative
    delete sumAlongDim;
    delete minus;
    delete oneMinus;
  }
}

///////////////////////////////////////////////////////////////////
// log softmax of a vector: the one row contract (softmaxnumerics::boundedRow, logarithmic).
template <typename T>
void logSoftMaxForVector_(void const* input, sd::LongType const* inShapeInfo, void* output,
                          sd::LongType const* outShapeInfo) {
  const sd::LongType length = shape::length(inShapeInfo);
  const int inputAxis = shape::rank(inShapeInfo) == 1 || shape::sizeAt(inShapeInfo, 0) != 1 ? 0 : 1;
  const int outputAxis = shape::rank(outShapeInfo) == 1 || shape::sizeAt(outShapeInfo, 0) != 1 ? 0 : 1;
  softmaxnumerics::boundedRow(reinterpret_cast<T const*>(input), shape::stride(inShapeInfo)[inputAxis],
                              reinterpret_cast<T*>(output), shape::stride(outShapeInfo)[outputAxis], length, true);
}

///////////////////////////////////////////////////////////////////
void logSoftMaxForVector(sd::LaunchContext* context, NDArray& input, NDArray& output) {
  if (!input.isVector() || !output.isVector())
    THROW_EXCEPTION("ops::helpers::logSoftMaxForVector function input and output arrays must be vectors !");

  auto xType = input.dataType();
  BUILD_SINGLE_SELECTOR(xType, logSoftMaxForVector_,
                        (input.buffer(), input.shapeInfo(), output.buffer(), output.shapeInfo()), SD_FLOAT_TYPES);
}

//////////////////////////////////////////////////////////////////////////
// The offset of the alpha element an input coordinate reads: alpha is right-aligned against the input and repeats
// along its unit dimensions.
static SD_INLINE sd::LongType preluAlphaOffset(const sd::LongType* coords, int rank, const sd::LongType* alphaShape,
                                               const sd::LongType* alphaStrides, int alphaRank) {
  sd::LongType offset = 0;
  for (int d = 0; d < alphaRank; ++d)
    if (alphaShape[d] != 1) offset += coords[d + rank - alphaRank] * alphaStrides[d];
  return offset;
}

template <typename X, typename Y>
static void prelu_(NDArray* input, NDArray* alpha, NDArray* output) {
  const sd::LongType inputLen = input->lengthOf();
  if (inputLen <= 0) return;

  using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, Y>::type>::type;
  const X* x = input->bufferAsT<X>();
  const Y* a = alpha->bufferAsT<Y>();
  X* z = output->bufferAsT<X>();
  const int rank = input->rankOf();
  const int alphaRank = alpha->rankOf();
  const sd::LongType* shapeOf = shape::shapeOf(input->shapeInfo());
  const sd::LongType* alphaShape = shape::shapeOf(alpha->shapeInfo());
  const size_t totalBytes = static_cast<size_t>(inputLen) * sizeof(X) * 2;
  const AccT zero = static_cast<AccT>(0);

  if (actDenseC_(input->shapeInfo()) && actDenseC_(output->shapeInfo()) && actDenseC_(alpha->shapeInfo())) {
    if (alpha->lengthOf() == 1) {
      const AccT slope = static_cast<AccT>(a[0]);
      actRunSpinOrParallel_(inputLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          const X value = x[i];
          const AccT av = static_cast<AccT>(value);
          z[i] = av < zero ? static_cast<X>(av * slope) : value;
        }
      });
      return;
    }
    if (shape::equalsSoft(input->shapeInfo(), alpha->shapeInfo())) {
      actRunSpinOrParallel_(inputLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          const X value = x[i];
          const AccT av = static_cast<AccT>(value);
          z[i] = av < zero ? static_cast<X>(av * static_cast<AccT>(a[i])) : value;
        }
      });
      return;
    }
    const int bAxis = preluSingleBroadcastAxis_(rank, shapeOf, alphaRank, alphaShape);
    if (bAxis >= 0) {
      sd::LongType outer = 1;
      for (int d = 0; d < bAxis; ++d) outer *= shapeOf[d];
      const sd::LongType C = shapeOf[bAxis];
      sd::LongType inner = 1;
      for (int d = bAxis + 1; d < rank; ++d) inner *= shapeOf[d];
      if (inner == 1) {
        actRunSpinOrParallel_(outer, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType o = start; o < stop; ++o) {
            const X* xRow = x + o * C;
            X* zRow = z + o * C;
            for (sd::LongType c = 0; c < C; ++c) {
              const X value = xRow[c];
              const AccT av = static_cast<AccT>(value);
              zRow[c] = av < zero ? static_cast<X>(av * static_cast<AccT>(a[c])) : value;
            }
          }
        });
      } else {
        const sd::LongType totalOC = outer * C;
        actRunSpinOrParallel_(totalOC, totalBytes, [=](sd::LongType start, sd::LongType stop) {
          for (sd::LongType oc = start; oc < stop; ++oc) {
            const sd::LongType c = oc % C;
            const AccT slope = static_cast<AccT>(a[c]);
            const X* xRow = x + oc * inner;
            X* zRow = z + oc * inner;
            for (sd::LongType k = 0; k < inner; ++k) {
              const X value = xRow[k];
              const AccT av = static_cast<AccT>(value);
              zRow[k] = av < zero ? static_cast<X>(av * slope) : value;
            }
          }
        });
      }
      return;
    }
  }

  const sd::LongType* xStrides = shape::stride(input->shapeInfo());
  const sd::LongType* zStrides = shape::stride(output->shapeInfo());
  const sd::LongType* alphaStrides = shape::stride(alpha->shapeInfo());

  actRunSpinOrParallel_(inputLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
    sd::LongType coords[SD_MAX_RANK];
    for (sd::LongType i = start; i < stop; i++) {
      INDEX2COORDS(i, rank, shapeOf, coords);
      sd::LongType xOffset, zOffset;
      COORDS2INDEX(rank, xStrides, coords, xOffset);
      COORDS2INDEX(rank, zStrides, coords, zOffset);
      // Read before the store: the output may alias the input.
      const X value = x[xOffset];
      if (static_cast<AccT>(value) < zero) {
        const Y slope = a[preluAlphaOffset(coords, rank, alphaShape, alphaStrides, alphaRank)];
        z[zOffset] = static_cast<X>(static_cast<AccT>(value) * static_cast<AccT>(slope));
      } else {
        z[zOffset] = value;
      }
    }
  });
}

void prelu(LaunchContext* context, NDArray* input, NDArray* alpha, NDArray* output) {
  if (input->isEmpty()) return;
  NDArray::preparePrimaryUse({output}, {input, alpha});
  BUILD_DOUBLE_SELECTOR(input->dataType(), alpha->dataType(), prelu_, (input, alpha, output), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input, alpha});
}

//////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
static void preluBP_(NDArray* input, NDArray* alpha, NDArray* dLdO, NDArray* dLdI, NDArray* dLdA) {
  const sd::LongType inputLen = input->lengthOf();
  const sd::LongType alphaLen = alpha->lengthOf();
  if (alphaLen <= 0) return;

  using AccT = typename simdOps::AggregateType<typename sd::math::promote_type<X, Y>::type>::type;
  const X* x = input->bufferAsT<X>();
  const Y* a = alpha->bufferAsT<Y>();
  const X* g = dLdO->bufferAsT<X>();
  X* dx = dLdI->bufferAsT<X>();
  Y* da = dLdA->bufferAsT<Y>();
  const int rank = input->rankOf();
  const int alphaRank = alpha->rankOf();
  const sd::LongType* shapeOf = shape::shapeOf(input->shapeInfo());
  const sd::LongType* alphaShape = shape::shapeOf(alpha->shapeInfo());
  const size_t totalBytes = static_cast<size_t>(inputLen) * sizeof(X) * 3;
  const AccT zero = static_cast<AccT>(0);

  if (inputLen > 0 && actDenseC_(input->shapeInfo()) && actDenseC_(alpha->shapeInfo()) &&
      actDenseC_(dLdO->shapeInfo()) && actDenseC_(dLdI->shapeInfo()) && actDenseC_(dLdA->shapeInfo())) {
    if (alphaLen == 1) {
      // Exact ascending sum order for scalar alphaGrad.
      const AccT slope = static_cast<AccT>(a[0]);
      AccT alphaAcc = zero;
      for (sd::LongType i = 0; i < inputLen; ++i) {
        const AccT value = static_cast<AccT>(x[i]);
        const AccT grad = static_cast<AccT>(g[i]);
        if (value < zero) {
          dx[i] = static_cast<X>(grad * slope);
          alphaAcc += grad * value;
        } else {
          dx[i] = static_cast<X>(grad);
        }
      }
      da[0] = static_cast<Y>(alphaAcc);
      return;
    }
    if (shape::equalsSoft(input->shapeInfo(), alpha->shapeInfo())) {
      actRunSpinOrParallel_(inputLen, totalBytes, [=](sd::LongType start, sd::LongType stop) {
        for (sd::LongType i = start; i < stop; ++i) {
          const AccT value = static_cast<AccT>(x[i]);
          const AccT grad = static_cast<AccT>(g[i]);
          if (value < zero) {
            dx[i] = static_cast<X>(grad * static_cast<AccT>(a[i]));
            da[i] = static_cast<Y>(grad * value);
          } else {
            dx[i] = static_cast<X>(grad);
            da[i] = static_cast<Y>(0);
          }
        }
      });
      return;
    }
    const int bAxis = preluSingleBroadcastAxis_(rank, shapeOf, alphaRank, alphaShape);
    if (bAxis >= 0) {
      sd::LongType outer = 1;
      for (int d = 0; d < bAxis; ++d) outer *= shapeOf[d];
      const sd::LongType C = shapeOf[bAxis];
      sd::LongType inner = 1;
      for (int d = bAxis + 1; d < rank; ++d) inner *= shapeOf[d];
      // Each channel c owns its disjoint elements in exact ascending (o, k) order:
      // 100% bit-identical to the sequential loop with zero atomics.
      actRunSpinOrParallel_(C, totalBytes, [=](sd::LongType startC, sd::LongType stopC) {
        for (sd::LongType c = startC; c < stopC; ++c) {
          const AccT slope = static_cast<AccT>(a[c]);
          AccT alphaAcc = zero;
          for (sd::LongType o = 0; o < outer; ++o) {
            const sd::LongType base = (o * C + c) * inner;
            const X* xRow = x + base;
            const X* gRow = g + base;
            X* dxRow = dx + base;
            for (sd::LongType k = 0; k < inner; ++k) {
              const AccT value = static_cast<AccT>(xRow[k]);
              const AccT grad = static_cast<AccT>(gRow[k]);
              if (value < zero) {
                dxRow[k] = static_cast<X>(grad * slope);
                alphaAcc += grad * value;
              } else {
                dxRow[k] = static_cast<X>(grad);
              }
            }
          }
          da[c] = static_cast<Y>(alphaAcc);
        }
      });
      return;
    }
  }

  const sd::LongType* xStrides = shape::stride(input->shapeInfo());
  const sd::LongType* gStrides = shape::stride(dLdO->shapeInfo());
  const sd::LongType* dxStrides = shape::stride(dLdI->shapeInfo());
  const sd::LongType* alphaStrides = shape::stride(alpha->shapeInfo());
  const sd::LongType* daStrides = shape::stride(dLdA->shapeInfo());

  // Each alpha element's gradient sums over every input position sharing it, in AccT, and is stored once. The sums
  // are indexed by alpha's logical (C-order) position, which preluAlphaOffset finds through a dense C-order shape.
  std::vector<AccT> alphaGrad(alphaLen, zero);
  std::vector<sd::LongType> denseStrides(alphaRank > 0 ? alphaRank : 1, 1);
  for (int d = alphaRank - 2; d >= 0; --d) denseStrides[d] = denseStrides[d + 1] * alphaShape[d + 1];

  sd::LongType coords[SD_MAX_RANK];
  for (sd::LongType i = 0; i < inputLen; ++i) {
    INDEX2COORDS(i, rank, shapeOf, coords);
    sd::LongType xOffset, gOffset, dxOffset;
    COORDS2INDEX(rank, xStrides, coords, xOffset);
    COORDS2INDEX(rank, gStrides, coords, gOffset);
    COORDS2INDEX(rank, dxStrides, coords, dxOffset);
    // Read before the store: dLdI may alias the input or dLdO.
    const AccT value = static_cast<AccT>(x[xOffset]);
    const AccT grad = static_cast<AccT>(g[gOffset]);
    if (value < zero) {
      const Y slope = a[preluAlphaOffset(coords, rank, alphaShape, alphaStrides, alphaRank)];
      dx[dxOffset] = static_cast<X>(grad * static_cast<AccT>(slope));
      alphaGrad[preluAlphaOffset(coords, rank, alphaShape, denseStrides.data(), alphaRank)] += grad * value;
    } else {
      dx[dxOffset] = static_cast<X>(grad);
    }
  }

  for (sd::LongType j = 0; j < alphaLen; ++j) {
    sd::LongType daOffset;
    INDEX2COORDS(j, alphaRank, alphaShape, coords);
    COORDS2INDEX(alphaRank, daStrides, coords, daOffset);
    da[daOffset] = static_cast<Y>(alphaGrad[j]);
  }
}

void preluBP(LaunchContext* context, NDArray* input, NDArray* alpha, NDArray* dLdO, NDArray* dLdI,
             NDArray* dLdA) {
  if (!dLdO->isSameShape(input) || !dLdI->isSameShape(input) || !dLdA->isSameShape(alpha))
    THROW_EXCEPTION("preluBP: dLdO and dLdI must have the input's shape, dLdA alpha's");
  if (dLdO->dataType() != input->dataType() || dLdI->dataType() != input->dataType() ||
      dLdA->dataType() != alpha->dataType())
    THROW_EXCEPTION("preluBP: dLdO and dLdI must have the input's type, dLdA alpha's");
  NDArray::preparePrimaryUse({dLdI, dLdA}, {input, alpha, dLdO});
  BUILD_DOUBLE_SELECTOR(input->dataType(), alpha->dataType(), preluBP_, (input, alpha, dLdO, dLdI, dLdA),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({dLdI, dLdA}, {input, alpha, dLdO});
}
template <typename T>
static void thresholdRelu_(NDArray *input, double threshold, NDArray* output) {
  auto routine = LAMBDA_T(_x, threshold) { return _x > (T)threshold ? _x : (T)0.f; });
  input->applyLambda<T>(routine, output);
}

void thresholdRelu(LaunchContext* context, NDArray* input, double threshold, NDArray* output) {
  BUILD_SINGLE_SELECTOR(input->dataType(), thresholdRelu_, (input, threshold, output), SD_COMMON_TYPES);
}

template <typename T>
static void thresholdReluDerivative_(sd::LaunchContext* context, NDArray* input, double theta, NDArray* dLdO,
                                     NDArray* output) {
  // Compare in double for every T. float16/bfloat16's own operator>(T, double)
  // overloads convert both sides to float before comparing, silently narrowing
  // theta; casting _x to double first bypasses those overloads (the cast is
  // exact: float16/bfloat16 -> float -> double never loses a bit) so every T
  // compares theta at full double precision, matching relu.cu's CUDA GateGrad.
  auto derivative = LAMBDA_TT(_x, grO, theta) {
    if (static_cast<double>(_x) > theta)
      return grO;
    else
      return static_cast<T>(0);
  });

  input->applyPairwiseLambda<T>(dLdO, derivative, output);
}

void thresholdReluDerivative(sd::LaunchContext* context, NDArray* input, double threshold, NDArray* dLdO,
                             NDArray* output) {
  // applyPairwiseLambda requires all arrays to share the same type. x is declared ANY but the
  // helper computes in a float type. When x is not float, casting dLdO down to x's dtype would
  // truncate the real gradient to an integer/bool, so cast x up to dLdO's float dtype instead
  // (the comparison against theta stays exact for any magnitude, same as a native-float x).
  // When x is already float, keep the existing float-to-float bridge (cast dLdO down to x's
  // own precision when they differ).
  NDArray* inputToUse = input;
  NDArray* inputCast = nullptr;
  NDArray* dLdOToUse = dLdO;
  NDArray* dLdOCast = nullptr;
  if (!DataTypeUtils::isR(input->dataType())) {
    inputCast = input->cast(dLdO->dataType());
    inputToUse = inputCast;
  } else if (dLdO->dataType() != input->dataType()) {
    dLdOCast = dLdO->cast(input->dataType());
    dLdOToUse = dLdOCast;
  }
  BUILD_SINGLE_SELECTOR(inputToUse->dataType(), thresholdReluDerivative_,
                        (context, inputToUse, threshold, dLdOToUse, output), SD_FLOAT_TYPES);
  if (inputCast != nullptr) delete inputCast;
  if (dLdOCast != nullptr) delete dLdOCast;
}

///////////////////////////////////////////////////////////////////
void logSoftmax(LaunchContext* context, NDArray* input, NDArray* output, const int dimension) {
  const int rank = input->rankOf();

  const int dim = dimension < 0 ? dimension + rank : dimension;
  // Every input, a vector or a length-1 axis included, is the one row contract
  // (softmaxnumerics::boundedRow, logarithmic) over the axis.
  BUILD_SINGLE_SELECTOR(input->dataType(), softmaxnumerics::rows, (input, output, dim, true), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void thresholdReluDerivative_,
                      (sd::LaunchContext * context, NDArray* input, double threshold, NDArray* dLdO, NDArray* output),
                      SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE( void logSoftMaxForVector_,
                      (void const* input, sd::LongType const* inShapeInfo, void* output,
                          sd::LongType const* outShapeInfo),
                      SD_FLOAT_TYPES);
BUILD_SINGLE_TEMPLATE( void _softMaxDerivForVector,
                      (sd::LaunchContext * context, const void* input, const sd::LongType* inShapeInfo, void* output),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
