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
#if NOT_EXCLUDED(OP_simpo_loss)
#include <ops/declarable/helpers/simpo_loss.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>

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
inline bool simpoIsDenseC_(const LongType* shapeInfo) {
  if (shape::order(shapeInfo) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(shapeInfo))) return false;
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
inline void simpoRunSpinOrParallel_(LongType length, Fn&& fn) {
  if (length <= 0) return;
  const int physMax = std::max(1, Environment::getInstance().maxMasterThreads());
  if (length < 4096 || physMax <= 1) {
    fn(0, length);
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
  if (length < 65536) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {length, static_cast<LongType>(cap), std::max<LongType>(2, length / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {length, static_cast<LongType>(cap), std::max<LongType>(2, length / 8192)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, length, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, length, 1, std::min<LongType>(length, physMax));
}
}  // namespace

// The contract is stated once in helpers/simpo_loss.h (shared with cuda/simpo_loss.cu).
template <typename X, typename Y, typename G>
static void simpoLossBp_(NDArray* chosenLP, NDArray* rejectedLP, NDArray* gradOut, NDArray* dChosenLP,
                         NDArray* dRejectedLP, double beta, double gamma) {
  using AccT = kernelspec::DoubleOrFloat32AccT<X, Y, G>;
  const LongType len = chosenLP->lengthOf();
  const AccT b = static_cast<AccT>(static_cast<X>(beta));
  const AccT gm = static_cast<AccT>(static_cast<X>(gamma));
  const AccT n = static_cast<AccT>(static_cast<X>(static_cast<double>(len)));
  const AccT one = static_cast<AccT>(1);
  const AccT zero = static_cast<AccT>(0);
  // Element 0 of the upstream gradient (bufferAsT is already at the view's base).
  const AccT scale = (static_cast<AccT>(gradOut->bufferAsT<G>()[0]) * b) / n;

  const X* c = chosenLP->bufferAsT<X>();
  const Y* r = rejectedLP->bufferAsT<Y>();
  X* dc = dChosenLP->bufferAsT<X>();
  Y* dr = dRejectedLP->bufferAsT<Y>();

  if (simpoIsDenseC_(chosenLP->shapeInfo()) && simpoIsDenseC_(rejectedLP->shapeInfo()) &&
      simpoIsDenseC_(dChosenLP->shapeInfo()) && simpoIsDenseC_(dRejectedLP->shapeInfo())) {
    simpoRunSpinOrParallel_(len, [=](LongType start, LongType stop) {
      for (LongType i = start; i < stop; ++i) {
        const AccT diff = b * ((static_cast<AccT>(c[i]) - static_cast<AccT>(r[i])) - gm);
        AccT sigmNeg;
        if (diff >= zero) {
          const AccT eNeg = math::sd_exp<AccT, AccT>(-diff);
          sigmNeg = eNeg / (one + eNeg);
        } else {
          sigmNeg = one / (one + math::sd_exp<AccT, AccT>(diff));
        }
        const AccT dChosen = scale * sigmNeg;
        dc[i] = static_cast<X>(dChosen);
        dr[i] = static_cast<Y>(-dChosen);
      }
    });
    return;
  }

  const auto cRank = chosenLP->rankOf(), rRank = rejectedLP->rankOf();
  const auto dcRank = dChosenLP->rankOf(), drRank = dRejectedLP->rankOf();
  const auto cShape = chosenLP->shapeOf(), rShape = rejectedLP->shapeOf();
  const auto dcShape = dChosenLP->shapeOf(), drShape = dRejectedLP->shapeOf();
  const auto cStrides = chosenLP->stridesOf(), rStrides = rejectedLP->stridesOf();
  const auto dcStrides = dChosenLP->stridesOf(), drStrides = dRejectedLP->stridesOf();

  simpoRunSpinOrParallel_(len, [=](LongType start, LongType stop) {
    LongType coords[SD_MAX_RANK];
    for (LongType i = start; i < stop; ++i) {
      LongType cOffset = 0, rOffset = 0, dcOffset = 0, drOffset = 0;
      INDEX2COORDS(i, cRank, cShape, coords);
      COORDS2INDEX(cRank, cStrides, coords, cOffset);
      INDEX2COORDS(i, rRank, rShape, coords);
      COORDS2INDEX(rRank, rStrides, coords, rOffset);
      INDEX2COORDS(i, dcRank, dcShape, coords);
      COORDS2INDEX(dcRank, dcStrides, coords, dcOffset);
      INDEX2COORDS(i, drRank, drShape, coords);
      COORDS2INDEX(drRank, drStrides, coords, drOffset);

      const AccT diff = b * ((static_cast<AccT>(c[cOffset]) - static_cast<AccT>(r[rOffset])) - gm);
      AccT sigmNeg;
      if (diff >= zero) {
        const AccT eNeg = math::sd_exp<AccT, AccT>(-diff);
        sigmNeg = eNeg / (one + eNeg);
      } else {
        sigmNeg = one / (one + math::sd_exp<AccT, AccT>(diff));
      }
      const AccT dChosen = scale * sigmNeg;
      dc[dcOffset] = static_cast<X>(dChosen);
      dr[drOffset] = static_cast<Y>(-dChosen);
    }
  });
}

void simpoLossBp(NDArray* chosenLP, NDArray* rejectedLP, NDArray* gradOut, NDArray* dChosenLP, NDArray* dRejectedLP,
                 double beta, double gamma, LaunchContext* context) {
  if (dChosenLP->dataType() != chosenLP->dataType() || dRejectedLP->dataType() != rejectedLP->dataType())
    THROW_EXCEPTION("simpo_loss_bp: each gradient must have the data type of its input");
  if (rejectedLP->lengthOf() != chosenLP->lengthOf() || dChosenLP->lengthOf() != chosenLP->lengthOf() ||
      dRejectedLP->lengthOf() != chosenLP->lengthOf())
    THROW_EXCEPTION("simpo_loss_bp: chosen, rejected and both gradients must have the same length");
  if (chosenLP->lengthOf() == 0) return;
  if (gradOut->lengthOf() < 1) THROW_EXCEPTION("simpo_loss_bp: the upstream gradient must hold one element");

  NDArray::preparePrimaryUse({dChosenLP, dRejectedLP}, {chosenLP, rejectedLP, gradOut});
  BUILD_TRIPLE_SELECTOR(chosenLP->dataType(), rejectedLP->dataType(), gradOut->dataType(), simpoLossBp_,
                        (chosenLP, rejectedLP, gradOut, dChosenLP, dRejectedLP, beta, gamma), SD_FLOAT_TYPES,
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({dChosenLP, dRejectedLP}, {chosenLP, rejectedLP, gradOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
