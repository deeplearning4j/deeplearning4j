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
#include <execution/Threads.h>
#include <helpers/ConstantTadHelper.h>
#include <ops/declarable/helpers/lrn.h>
#include <ops/op_types.h>

#include <vector>
#if NOT_EXCLUDED(OP_lrn)
namespace sd {
namespace ops {
namespace helpers {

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
// The row's squares go to per-worker scratch first, then one sliding window sum over them gives every S_j, so each
// row is O(tadLen) whatever the window width. Element j of the output is written only after x_j is read and no
// later step reads x again, so the output may be exactly the input view (lrn is inplaceable); lrnFunctor routes any
// other storage sharing through a scratch output. Math runs in AccT.
template <typename T>
static void lrnFunctor_(NDArray* input, NDArray* output, const int depthBefore, const int depthAfter,
                        const double bias, const double alpha, const double beta) {
  using AccT = typename simdOps::AggregateType<T>::type;

  const int rank = input->rankOf();
  const sd::LongType tadLen = input->sizeAt(-1);
  if (tadLen < 1 || input->lengthOf() == 0) return;

  auto inTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(input->shapeInfo(), rank - 1);
  auto outTadPack = sd::ConstantTadHelper::getInstance().tadForDimensions(output->shapeInfo(), rank - 1);

  const sd::LongType numOfTads = inTadPack->numberOfTads();
  const sd::LongType* inTadOffsets = inTadPack->primaryOffsets();
  const sd::LongType* outTadOffsets = outTadPack->primaryOffsets();

  const std::vector<sd::LongType> xOff = lrnRowOffsets(inTadPack->primaryShapeInfo(), tadLen);
  const std::vector<sd::LongType> zOff = lrnRowOffsets(outTadPack->primaryShapeInfo(), tadLen);

  const T* inBuff = reinterpret_cast<const T*>(input->buffer());
  T* outBuff = reinterpret_cast<T*>(output->buffer());

  const AccT tbias = static_cast<AccT>(bias);
  const AccT talpha = static_cast<AccT>(alpha);
  const AccT tbeta = static_cast<AccT>(beta);
  // S_0 covers [0, depthAfter]
  const sd::LongType firstWindowEnd = sd::math::sd_min<sd::LongType>(static_cast<sd::LongType>(depthAfter), tadLen - 1);

  auto func = PRAGMA_THREADS_FOR {
    // per-worker scratch, reused by every row this worker handles
    std::vector<AccT> squaresOf(static_cast<size_t>(tadLen));

    for (auto i = start; i < stop; i++) {
      const T* x = inBuff + inTadOffsets[i];
      T* y = outBuff + outTadOffsets[i];

      for (sd::LongType s = 0; s < tadLen; ++s) {
        const AccT v = static_cast<AccT>(x[xOff[s]]);
        squaresOf[s] = v * v;
      }

      AccT window = static_cast<AccT>(0);
      for (sd::LongType s = 0; s <= firstWindowEnd; ++s) window += squaresOf[s];

      for (sd::LongType j = 0; j < tadLen; ++j) {
        if (j > 0) {
          const sd::LongType entering = j + depthAfter;
          const sd::LongType leaving = j - depthBefore - 1;
          if (entering < tadLen) window += squaresOf[entering];
          if (leaving >= 0) window -= squaresOf[leaving];
        }
        const AccT xj = static_cast<AccT>(x[xOff[j]]);
        y[zOff[j]] = static_cast<T>(xj / sd::math::sd_pow<AccT, AccT, AccT>(tbias + talpha * window, tbeta));
      }
    }
  };

  samediff::Threads::parallel_tad(func, 0, numOfTads);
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
// Pass 1 slides the squared-sum window W and keeps, per element, g_j * f_j^-beta and t_j = g_j * x_j * f_j^(-beta-1).
// Pass 2 slides a window sum of t over M and writes dx_j. Both passes are O(tadLen) per row; math runs in AccT.
// Pass 1 only reads; pass 2 reads x_j and then writes dx_j, so gradI may be exactly the input view (lrn_bp is
// inplaceable) or exactly the gradO view. lrnBP routes any other storage sharing through a scratch output.
template <typename X, typename G>
static void lrnBP_(NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore, const int depthAfter,
                   const float bias, const float alpha, const float beta) {
  using AccT = typename simdOps::AggregateType<X>::type;

  const int rank = input.rankOf();
  const sd::LongType tadLen = input.sizeAt(-1);
  if (tadLen < 1 || input.lengthOf() == 0) return;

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

  const X* inBuff = reinterpret_cast<const X*>(input.buffer());
  const G* gradOBuff = reinterpret_cast<const G*>(gradO.buffer());
  X* gradIBuff = reinterpret_cast<X*>(gradI.buffer());

  const AccT tbias = static_cast<AccT>(bias);
  const AccT talpha = static_cast<AccT>(alpha);
  const AccT tbeta = static_cast<AccT>(beta);
  const AccT twoAlphaBeta = static_cast<AccT>(2) * talpha * tbeta;
  // W(0) = [0, depthAfter] for pass 1, M(0) = [0, depthBefore] for pass 2
  const sd::LongType forwardFirstEnd =
      sd::math::sd_min<sd::LongType>(static_cast<sd::LongType>(depthAfter), tadLen - 1);
  const sd::LongType mirroredFirstEnd =
      sd::math::sd_min<sd::LongType>(static_cast<sd::LongType>(depthBefore), tadLen - 1);

  auto func = PRAGMA_THREADS_FOR {
    // per-worker scratch, reused by every row this worker handles
    std::vector<AccT> scratch(static_cast<size_t>(2 * tadLen));
    AccT* scaledG = scratch.data();  // g_j * f_j^-beta
    AccT* t = scaledG + tadLen;      // g_j * x_j * f_j^(-beta-1)

    for (auto i = start; i < stop; i++) {
      const X* x = inBuff + inTadOffsets[i];
      const G* g = gradOBuff + gradOTadOffsets[i];
      X* z = gradIBuff + gradITadOffsets[i];

      // pass 1: sliding squared sum S_j over W(j)
      AccT squares = static_cast<AccT>(0);
      for (sd::LongType s = 0; s <= forwardFirstEnd; ++s) {
        const AccT v = static_cast<AccT>(x[xOff[s]]);
        squares += v * v;
      }
      for (sd::LongType j = 0; j < tadLen; ++j) {
        if (j > 0) {
          const sd::LongType entering = j + depthAfter;
          const sd::LongType leaving = j - depthBefore - 1;
          if (entering < tadLen) {
            const AccT v = static_cast<AccT>(x[xOff[entering]]);
            squares += v * v;
          }
          if (leaving >= 0) {
            const AccT v = static_cast<AccT>(x[xOff[leaving]]);
            squares -= v * v;
          }
        }
        const AccT f = tbias + talpha * squares;
        const AccT fPow = sd::math::sd_pow<AccT, AccT, AccT>(f, -tbeta - static_cast<AccT>(1));
        const AccT gj = static_cast<AccT>(g[gOff[j]]);
        scaledG[j] = gj * fPow * f;
        t[j] = gj * static_cast<AccT>(x[xOff[j]]) * fPow;
      }

      // pass 2: sliding sum of t over the mirrored window M(j), then dx_j
      AccT window = static_cast<AccT>(0);
      for (sd::LongType s = 0; s <= mirroredFirstEnd; ++s) window += t[s];
      for (sd::LongType j = 0; j < tadLen; ++j) {
        if (j > 0) {
          const sd::LongType entering = j + depthBefore;
          const sd::LongType leaving = j - depthAfter - 1;
          if (entering < tadLen) window += t[entering];
          if (leaving >= 0) window -= t[leaving];
        }
        const AccT xj = static_cast<AccT>(x[xOff[j]]);
        z[zOff[j]] = static_cast<X>(scaledG[j] - twoAlphaBeta * xj * window);
      }
    }
  };

  samediff::Threads::parallel_tad(func, 0, numOfTads);
}

void lrnBP(sd::graph::Context& block, NDArray& input, NDArray& gradO, NDArray& gradI, const int depthBefore,
           const int depthAfter, const float bias, const float alpha, const float beta) {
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
