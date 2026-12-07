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
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include <algorithm>
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/lrn.h>
#include <ops/op_types.h>
#include <system/Environment.h>

#include <vector>
#if NOT_EXCLUDED(OP_lrn)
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
void runLrnRows_(sd::LongType numTads, sd::LongType rowWork, Fn&& fn) {
  if (numTads <= 0) return;
  if (numTads == 1 || numTads * rowWork <= 4096) {
    fn(0, numTads);
    return;
  }
  const int maxT = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physCap = std::min(16, maxT);
  const sd::LongType minChunk = std::max<sd::LongType>(1, 4096 / std::max<sd::LongType>(1, rowWork));
  const sd::LongType byChunk = std::max<sd::LongType>(1, (numTads + minChunk - 1) / minChunk);
  const int workers = static_cast<int>(std::min<sd::LongType>(physCap, byChunk));
  if (workers <= 1) {
    fn(0, numTads);
    return;
  }
  struct Ctx {
    sd::LongType numTads;
    int workers;
    Fn* fn;
  };
  Ctx ctx{numTads, workers, &fn};
  auto task = [](int tid, void* raw) {
    const auto* c = static_cast<const Ctx*>(raw);
    const sd::LongType s = (static_cast<sd::LongType>(tid) * c->numTads) / c->workers;
    const sd::LongType e = (static_cast<sd::LongType>(tid + 1) * c->numTads) / c->workers;
    if (s < e) (*c->fn)(s, e);
  };
  const bool ran = (workers <= sd::detail::cpuDecodeSpinPoolMaxThreads())
                       ? sd::detail::tryRunCpuDecodeSpinTasks(workers, task, &ctx)
                       : (workers <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                          sd::detail::tryRunCpuWideSpinTasks(workers, task, &ctx));
  if (!ran) {
    auto fallback = PRAGMA_THREADS_FOR {
      for (sd::LongType tid = start; tid < stop; ++tid) {
        task(static_cast<int>(tid), &ctx);
      }
    };
    samediff::Threads::parallel_tad(fallback, 0, workers);
  }
}
}  // namespace

// every row of a TAD pack shares one shape and stride, so the in-row element offsets are computed once
static std::vector<sd::LongType> lrnRowOffsets(const sd::LongType* tadShapeInfo, const sd::LongType tadLen) {
  const sd::LongType tadRank = shape::rank(tadShapeInfo);
  const sd::LongType* tadShape = shape::shapeOf(tadShapeInfo);
  const sd::LongType* tadStride = shape::stride(tadShapeInfo);
  std::vector<sd::LongType> offsets(static_cast<size_t>(tadLen));
  for (sd::LongType j = 0; j < tadLen; ++j) {
    sd::LongType coords[SD_MAX_RANK];
    sd::LongType offset;
    INDEX2COORDS(j, tadRank, tadShape, coords);
    COORDS2INDEX(tadRank, tadStride, coords, offset);
    offsets[static_cast<size_t>(j)] = offset;
  }
  return offsets;
}

//////////////////////////////////////////////////////////////////////////
// Forward, along the last axis, over the window [j - depthBefore, j + depthAfter] clipped to the row:
//   y_j = x_j / f_j^beta,   f_j = bias + alpha * S_j,   S_j = sum_{s = j - depthBefore}^{j + depthAfter} x_s^2
// The row's squares go to per-worker scratch first, then each S_j is summed directly over its own clipped window in
// ascending s, the same order helpers/cuda/lrn.cu uses. It is never a running window that adds the entering square
// and subtracts the leaving one: a non-finite or overflowed square would stay in such a sum after leaving the window
// (inf - inf = NaN), and finite ones would cancel catastrophically. Element j of the output is written only after
// x_j is read and no later step reads x_j again, so the output may be exactly the input view (lrn is inplaceable);
// lrnFunctor routes any other storage sharing through a scratch output. Math runs in AccT.
template <typename T>
static void lrnFunctor_(NDArray* input, NDArray* output, const int depthBefore, const int depthAfter,
                        const double bias, const double alpha, const double beta) {
  using AccT = typename simdOps::AggregateType<T>::type;

  const int rank = input->rankOf();
  const sd::LongType tadLen = input->sizeAt(-1);
  if (tadLen < 1 || input->lengthOf() == 0) return;

  const T* inBuff = reinterpret_cast<const T*>(input->buffer());
  T* outBuff = reinterpret_cast<T*>(output->buffer());

  const AccT tbias = static_cast<AccT>(bias);
  const AccT talpha = static_cast<AccT>(alpha);
  const AccT tbeta = static_cast<AccT>(beta);

  if (shape::isDenseRowMajor(input->shapeInfo()) && shape::isDenseRowMajor(output->shapeInfo())) {
    const sd::LongType numOfTads = input->lengthOf() / tadLen;
    const sd::LongType rowWork = tadLen * static_cast<sd::LongType>(std::max(1, depthBefore + depthAfter + 1));
    runLrnRows_(numOfTads, rowWork, [&](sd::LongType r0, sd::LongType r1) {
      std::vector<AccT> squaresOf(static_cast<size_t>(tadLen));
      AccT* sq = squaresOf.data();
      for (sd::LongType i = r0; i < r1; ++i) {
        const T* x = inBuff + i * tadLen;
        T* y = outBuff + i * tadLen;
        for (sd::LongType s = 0; s < tadLen; ++s) {
          const AccT v = static_cast<AccT>(x[s]);
          sq[s] = v * v;
        }
        for (sd::LongType j = 0; j < tadLen; ++j) {
          const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthBefore);
          const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthAfter + 1, tadLen);
          AccT window = static_cast<AccT>(0);
          for (sd::LongType s = begin; s < end; ++s) window += sq[s];
          const AccT xj = static_cast<AccT>(x[j]);
          y[j] = static_cast<T>(xj / sd::math::sd_pow<AccT, AccT, AccT>(tbias + talpha * window, tbeta));
        }
      }
    });
    return;
  }

  auto inTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), rank - 1);
  auto outTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), rank - 1);

  const sd::LongType numOfTads = inTadPack->numberOfTads();
  const sd::LongType* inTadOffsets = inTadPack->primaryOffsets();
  const sd::LongType* outTadOffsets = outTadPack->primaryOffsets();

  const std::vector<sd::LongType> xOff = lrnRowOffsets(inTadPack->primaryShapeInfo(), tadLen);
  const std::vector<sd::LongType> zOff = lrnRowOffsets(outTadPack->primaryShapeInfo(), tadLen);

  const sd::LongType rowWork = tadLen * static_cast<sd::LongType>(std::max(1, depthBefore + depthAfter + 1));
  runLrnRows_(numOfTads, rowWork, [&](sd::LongType r0, sd::LongType r1) {
    std::vector<AccT> squaresOf(static_cast<size_t>(tadLen));
    for (sd::LongType i = r0; i < r1; ++i) {
      const T* x = inBuff + inTadOffsets[i];
      T* y = outBuff + outTadOffsets[i];

      for (sd::LongType s = 0; s < tadLen; ++s) {
        const AccT v = static_cast<AccT>(x[xOff[s]]);
        squaresOf[s] = v * v;
      }

      for (sd::LongType j = 0; j < tadLen; ++j) {
        const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthBefore);
        const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthAfter + 1, tadLen);
        AccT window = static_cast<AccT>(0);
        for (sd::LongType s = begin; s < end; ++s) window += squaresOf[s];
        const AccT xj = static_cast<AccT>(x[xOff[j]]);
        y[zOff[j]] = static_cast<T>(xj / sd::math::sd_pow<AccT, AccT, AccT>(tbias + talpha * window, tbeta));
      }
    }
  });
}

sd::Status lrnFunctor(sd::graph::Context& block, NDArray* input, NDArray* output, int depthBefore, int depthAfter,
                      double bias, double alpha, double beta) {
  sd_debug("MKL-DNN is not used for lrn!\n", 0);
  if (lrnOutputNeedsScratch(*input, *output)) {
    NDArray scratch(output, false, output->getContext());
    BUILD_SINGLE_SELECTOR(input->dataType(), lrnFunctor_,
                          (input, &scratch, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES);
    output->assign(&scratch);
    return sd::Status::OK;
  }
  BUILD_SINGLE_SELECTOR(input->dataType(), lrnFunctor_, (input, output, depthBefore, depthAfter, bias, alpha, beta),
                        SD_FLOAT_TYPES);
  return sd::Status::OK;
}

//////////////////////////////////////////////////////////////////////////
// Forward (lrnFunctor_ above), along the last axis, window W(i) = [i - depthBefore, i + depthAfter]:
//   y_i = x_i * f_i^-beta,   f_i = bias + alpha * S_i,   S_i = sum_{s in W(i)} x_s^2
// Vector-Jacobian product for the upstream gradient g. dS_i/dx_j = 2 x_j exactly when j lies in W(i), i.e. when i
// lies in the mirrored window M(j) = [j - depthAfter, j + depthBefore]:
//   dx_j = g_j * f_j^-beta - 2 * alpha * beta * x_j * sum_{i in M(j)} g_i * x_i * f_i^(-beta-1)
// Pass 1 sums the squares over W(j) and keeps, per element, g_j * f_j^-beta and t_j = g_j * x_j * f_j^(-beta-1).
// Pass 2 sums t over M(j) and writes dx_j. Both sums run directly over each clipped window in ascending order (as
// helpers/cuda/lrn.cu does), never as a running add-entering/subtract-leaving window, which keeps a non-finite term
// after it leaves (inf - inf = NaN). g_j * f_j^-beta is its own pow, never g_j * f_j^(-beta-1) * f_j: when x^2
// overflows, f_j = inf and that product is 0 * inf = NaN instead of 0. Math runs in AccT.
// Pass 1 only reads; pass 2 reads x_j and then writes dx_j, so gradI may be exactly the input view (lrn_bp is
// inplaceable) or exactly the gradO view. lrnBP routes any other storage sharing through a scratch output.
template <typename X, typename G>
static void lrnBP_(NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore, const int depthAfter,
                   const double bias, const double alpha, const double beta) {
  using AccT = typename simdOps::AggregateType<X>::type;

  const int rank = input.rankOf();
  const sd::LongType tadLen = input.sizeAt(-1);
  if (tadLen < 1 || input.lengthOf() == 0) return;

  const X* inBuff = reinterpret_cast<const X*>(input.buffer());
  const G* gradOBuff = reinterpret_cast<const G*>(gradO.buffer());
  X* gradIBuff = reinterpret_cast<X*>(gradI.buffer());

  const AccT tbias = static_cast<AccT>(bias);
  const AccT talpha = static_cast<AccT>(alpha);
  const AccT tbeta = static_cast<AccT>(beta);
  const AccT twoAlphaBeta = static_cast<AccT>(2) * talpha * tbeta;
  const sd::LongType rowWork = tadLen * static_cast<sd::LongType>(std::max(1, depthBefore + depthAfter + 1)) * 2;

  if (shape::isDenseRowMajor(input.shapeInfo()) && shape::isDenseRowMajor(gradO.shapeInfo()) &&
      shape::isDenseRowMajor(gradI.shapeInfo())) {
    const sd::LongType numOfTads = input.lengthOf() / tadLen;
    runLrnRows_(numOfTads, rowWork, [&](sd::LongType r0, sd::LongType r1) {
      std::vector<AccT> scratch(static_cast<size_t>(3 * tadLen));
      AccT* scaledG = scratch.data();
      AccT* t = scaledG + tadLen;
      AccT* squaresOf = t + tadLen;
      for (sd::LongType i = r0; i < r1; ++i) {
        const X* x = inBuff + i * tadLen;
        const G* g = gradOBuff + i * tadLen;
        X* z = gradIBuff + i * tadLen;
        for (sd::LongType s = 0; s < tadLen; ++s) {
          const AccT v = static_cast<AccT>(x[s]);
          squaresOf[s] = v * v;
        }
        for (sd::LongType j = 0; j < tadLen; ++j) {
          const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthBefore);
          const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthAfter + 1, tadLen);
          AccT squares = static_cast<AccT>(0);
          for (sd::LongType s = begin; s < end; ++s) squares += squaresOf[s];
          const AccT f = tbias + talpha * squares;
          const AccT fPow = sd::math::sd_pow<AccT, AccT, AccT>(f, -tbeta - static_cast<AccT>(1));
          const AccT gj = static_cast<AccT>(g[j]);
          scaledG[j] = gj * sd::math::sd_pow<AccT, AccT, AccT>(f, -tbeta);
          t[j] = gj * (static_cast<AccT>(x[j]) * fPow);
        }
        for (sd::LongType j = 0; j < tadLen; ++j) {
          const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthAfter);
          const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthBefore + 1, tadLen);
          AccT window = static_cast<AccT>(0);
          for (sd::LongType s = begin; s < end; ++s) window += t[s];
          const AccT xj = static_cast<AccT>(x[j]);
          z[j] = static_cast<X>(scaledG[j] - twoAlphaBeta * xj * window);
        }
      }
    });
    return;
  }

  auto inTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(input.shapeInfo(), rank - 1);
  auto gradOTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(gradO.shapeInfo(), rank - 1);
  auto gradITadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(gradI.shapeInfo(), rank - 1);

  const sd::LongType numOfTads = inTadPack->numberOfTads();
  const sd::LongType* inTadOffsets = inTadPack->primaryOffsets();
  const sd::LongType* gradOTadOffsets = gradOTadPack->primaryOffsets();
  const sd::LongType* gradITadOffsets = gradITadPack->primaryOffsets();

  const std::vector<sd::LongType> xOff = lrnRowOffsets(inTadPack->primaryShapeInfo(), tadLen);
  const std::vector<sd::LongType> gOff = lrnRowOffsets(gradOTadPack->primaryShapeInfo(), tadLen);
  const std::vector<sd::LongType> zOff = lrnRowOffsets(gradITadPack->primaryShapeInfo(), tadLen);

  runLrnRows_(numOfTads, rowWork, [&](sd::LongType r0, sd::LongType r1) {
    // per-worker scratch, reused by every row this worker handles
    std::vector<AccT> scratch(static_cast<size_t>(3 * tadLen));
    AccT* scaledG = scratch.data();      // g_j * f_j^-beta
    AccT* t = scaledG + tadLen;          // g_j * x_j * f_j^(-beta-1)
    AccT* squaresOf = t + tadLen;        // x_j^2

    for (sd::LongType i = r0; i < r1; ++i) {
      const X* x = inBuff + inTadOffsets[i];
      const G* g = gradOBuff + gradOTadOffsets[i];
      X* z = gradIBuff + gradITadOffsets[i];

      for (sd::LongType s = 0; s < tadLen; ++s) {
        const AccT v = static_cast<AccT>(x[xOff[s]]);
        squaresOf[s] = v * v;
      }

      // pass 1: squared sum S_j over W(j)
      for (sd::LongType j = 0; j < tadLen; ++j) {
        const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthBefore);
        const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthAfter + 1, tadLen);
        AccT squares = static_cast<AccT>(0);
        for (sd::LongType s = begin; s < end; ++s) squares += squaresOf[s];
        const AccT f = tbias + talpha * squares;
        const AccT fPow = sd::math::sd_pow<AccT, AccT, AccT>(f, -tbeta - static_cast<AccT>(1));
        const AccT gj = static_cast<AccT>(g[gOff[j]]);
        scaledG[j] = gj * sd::math::sd_pow<AccT, AccT, AccT>(f, -tbeta);
        // x_j * f_j^(-beta-1) first: it is bounded (|x| (bias + alpha x^2)^(-beta-1)) and never overflows,
        // while g_j * x_j can (FLT_MAX * FLT_MAX = inf), and inf * fPow with fPow = 0 (f = inf) is NaN.
        t[j] = gj * (static_cast<AccT>(x[xOff[j]]) * fPow);
      }

      // pass 2: sum of t over the mirrored window M(j), then dx_j
      for (sd::LongType j = 0; j < tadLen; ++j) {
        const sd::LongType begin = sd::math::sd_max<sd::LongType>(0, j - depthAfter);
        const sd::LongType end = sd::math::sd_min<sd::LongType>(j + depthBefore + 1, tadLen);
        AccT window = static_cast<AccT>(0);
        for (sd::LongType s = begin; s < end; ++s) window += t[s];
        const AccT xj = static_cast<AccT>(x[xOff[j]]);
        z[zOff[j]] = static_cast<X>(scaledG[j] - twoAlphaBeta * xj * window);
      }
    }
  });
}

void lrnBP(sd::graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore,
           const int depthAfter, const double bias, const double alpha, const double beta) {
  if (lrnBpOutputNeedsScratch(input, gradO, gradI)) {
    NDArray scratch(&gradI, false, gradI.getContext());
    BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), lrnBP_,
                          (input, gradO, scratch, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES,
                          SD_FLOAT_TYPES);
    gradI.assign(&scratch);
    return;
  }
  BUILD_DOUBLE_SELECTOR(input.dataType(), gradO.dataType(), lrnBP_,
                        (input, gradO, gradI, depthBefore, depthAfter, bias, alpha, beta), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
