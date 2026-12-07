/* ******************************************************************************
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
#if NOT_EXCLUDED(OP_softmax)
#include <vector>
#include <array/DataTypeUtils.h>
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <helpers/ConstantTadHelper.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/activations.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>

// The native CPU dedicated kernel for softmax_bp (ADR-0141's CPU row-kernel
// migration). dx = s * (dy - sum_axis(s * dy)) -- read KernelSpecOpTable.cpp's
// "softmax_bp" row and NormContract.cpp's softmaxBpProgram comment first for
// the exact, already bit-verified native sequence this kernel replays:
// temp_j := storageRound_T(dy_j * s_j); r0 := sum_j temp_j; diff_j :=
// storageRound_T(dy_j - storageRound_T(r0)); dx_j := storageRound_T(s_j *
// diff_j). The one row reduction (r0) now folds through
// kernelspec::resolveReduceBlock(softmaxRowBlock(), rowLen) via
// RowBlockFold.h's rowBlockFold -- the identical tree forward softmax's own
// SoftmaxNumerics.h already folds its sum-of-exp pass through -- instead of
// the generic per-TAD NDArray::reduceAlongDimension this op's CPU math used
// before (still the real native CUDA execution, unchanged, in
// helpers/cuda/softmax_bp.cu).
//
// softmax_bp's DECLARE_TYPES does not call setSameMode(true), so gradO,
// softmaxedOut and gradI/output may legally carry independent float dtypes.
// The dedicated kernel below assumes the realistic, KernelSpec-modeled case
// (all three share one storage dtype T, exactly what every compiled lane
// that resolves this row ever instantiates) and is templated on that single
// T; a genuine dtype mismatch, or a gradO that only broadcasts to s, runs
// softmaxBpComposite below, the unchanged, fully dtype- and broadcast-general
// prior implementation.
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
static inline bool softmaxBpIsDenseC_(NDArray* arr) {
  const LongType* si = arr->shapeInfo();
  if (shape::order(si) != 'c' || !shape::strideDescendingCAscendingF(const_cast<LongType*>(si))) return false;
  const int r = shape::rank(si);
  const LongType* shp = shape::shapeOf(si);
  const LongType* str = shape::stride(si);
  LongType expected = 1;
  for (int d = r - 1; d >= 0; --d) {
    if (shp[d] > 1 && str[d] != expected) return false;
    expected *= shp[d];
  }
  return true;
}

template <typename Fn>
static void softmaxBpRunSpinOrParallel_(LongType totalRows, LongType totalWork, Fn&& fn) {
  if (totalRows <= 0) return;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (totalRows <= 1 || physMax <= 1 || totalWork < 16384) {
    fn(0, totalRows);
    return;
  }
  using FnT = typename std::remove_reference<Fn>::type;
  struct SpinCtx {
    FnT* fn;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int tid, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType s = tid * base + (tid < rem ? tid : rem);
    const LongType e = s + base + (tid < rem ? 1 : 0);
    if (s < e) (*c->fn)(s, e);
  };
  if (totalWork < 262144) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalRows, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 32768)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalRows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_tad(work, 0, totalRows, 1, std::min<LongType>(totalRows, physMax));
}
}  // namespace

// The exact prior native implementation (byte-identical to the NDArray
// sequence helpers/cuda/softmax_bp.cu still runs): kept here, unchanged, as
// the CPU fallback for operand dtype combinations the dedicated row kernel
// below does not cover.
static void softmaxBpComposite(NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  gradI->assign(softmaxedOut);

  std::vector<sd::LongType> dimVector = {dimension};
  auto* temp = (*gradI) * (*gradO);
  auto* sumAlongDim = temp->reduceAlongDimension(reduce::Sum, &dimVector, true);
  delete temp;

  auto* diff = (*gradO) - (*sumAlongDim);
  if (sumAlongDim != nullptr && !sumAlongDim->isView()) delete sumAlongDim;

  auto* result = (*gradI) * (*diff);
  delete diff;

  gradI->assign(result);
  delete result;
}

template <typename T>
static void softmaxBpRow_(NDArray* gradO, NDArray* s, NDArray* gradI, int axis) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType rowLen = gradO->sizeAt(axis);
  if (rowLen <= 0 || gradO->lengthOf() <= 0) return;
  const T* dy = gradO->bufferAsT<T>();
  const T* sb = s->bufferAsT<T>();
  T* dx = gradI->bufferAsT<T>();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::softmaxRowBlock(), rowLen);

  const int normAxis = axis < 0 ? axis + gradO->rankOf() : axis;
  if (normAxis == gradO->rankOf() - 1 && softmaxBpIsDenseC_(gradO) && softmaxBpIsDenseC_(s) && softmaxBpIsDenseC_(gradI)) {
    const LongType count = gradO->lengthOf() / rowLen;
    softmaxBpRunSpinOrParallel_(count, count * rowLen * 4, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const T* dyRow = dy + row * rowLen;
        const T* sRow = sb + row * rowLen;
        T* dxRow = dx + row * rowLen;
        const AccT r0 = rowBlockFold<AccT>(
            rowLen, block,
            [&](LongType j) {
              const AccT product = static_cast<AccT>(dyRow[j]) * static_cast<AccT>(sRow[j]);
              return static_cast<AccT>(static_cast<T>(product));
            });
        const T r0T = static_cast<T>(r0);
        const AccT r0Acc = static_cast<AccT>(r0T);
        for (LongType j = 0; j < rowLen; ++j) {
          const T diffT = static_cast<T>(static_cast<AccT>(dyRow[j]) - r0Acc);
          dxRow[j] = static_cast<T>(static_cast<AccT>(sRow[j]) * static_cast<AccT>(diffT));
        }
      }
    });
    return;
  }

  auto gradOPack = ConstantTadHelper::getInstance().tadForDimensions(gradO->shapeInfo(), static_cast<LongType>(axis));
  auto sPack = ConstantTadHelper::getInstance().tadForDimensions(s->shapeInfo(), static_cast<LongType>(axis));
  auto gradIPack = ConstantTadHelper::getInstance().tadForDimensions(gradI->shapeInfo(), static_cast<LongType>(axis));
  const auto* gradOOffsets = gradOPack->primaryOffsets();
  const auto* sOffsets = sPack->primaryOffsets();
  const auto* gradIOffsets = gradIPack->primaryOffsets();
  const LongType count = gradOPack->numberOfTads();
  const LongType dyStride = gradO->strideAt(axis);
  const LongType sStride = s->strideAt(axis);
  const LongType dxStride = gradI->strideAt(axis);
  softmaxBpRunSpinOrParallel_(count, count * rowLen * 4, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const T* dyRow = dy + gradOOffsets[row];
      const T* sRow = sb + sOffsets[row];
      T* dxRow = dx + gradIOffsets[row];
      const AccT r0 = rowBlockFold<AccT>(
          rowLen, block,
          [&](LongType j) {
            const AccT product = static_cast<AccT>(dyRow[j * dyStride]) * static_cast<AccT>(sRow[j * sStride]);
            return static_cast<AccT>(static_cast<T>(product));
          });
      const T r0T = static_cast<T>(r0);
      const AccT r0Acc = static_cast<AccT>(r0T);
      for (LongType j = 0; j < rowLen; ++j) {
        const T diffT = static_cast<T>(static_cast<AccT>(dyRow[j * dyStride]) - r0Acc);
        dxRow[j * dxStride] = static_cast<T>(static_cast<AccT>(sRow[j * sStride]) * static_cast<AccT>(diffT));
      }
    }
  });
}

void softmaxBp(LaunchContext* context, NDArray* gradO, NDArray* softmaxedOut, NDArray* gradI, const int dimension) {
  NDArray::preparePrimaryUse({gradI}, {gradO, softmaxedOut});
  // The row kernel walks gradO, s and gradI as aligned TADs along `dimension`, so it needs all three in one
  // shape. gradO may legally be broadcastable to s instead -- the loss seed for a non-scalar loss is a scalar
  // one -- and the composite broadcasts it, exactly as the CUDA helper does for every call.
  const bool aligned = gradO->isSameShape(softmaxedOut) && gradI->isSameShape(softmaxedOut);
  if (aligned && gradO->dataType() == softmaxedOut->dataType() && softmaxedOut->dataType() == gradI->dataType()) {
    BUILD_SINGLE_SELECTOR(gradI->dataType(), softmaxBpRow_, (gradO, softmaxedOut, gradI, dimension), SD_FLOAT_TYPES);
  } else {
    softmaxBpComposite(gradO, softmaxedOut, gradI, dimension);
  }
  NDArray::registerPrimaryUse({gradI}, {gradO, softmaxedOut});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
