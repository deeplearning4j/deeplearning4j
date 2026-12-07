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
#if NOT_EXCLUDED(OP_log_softmax)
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

// The native CPU dedicated kernel for log_softmax_bp (ADR-0141's CPU
// row-kernel migration). gradI := gradO - storageRound_T(s * sum_axis(gradO)),
// where s = softmax(input) is recomputed via the EXISTING fused forward
// softmax kernel (helpers::softmax -> SoftmaxNumerics.h, already compliant --
// unchanged here). Read KernelSpecOpTable.cpp's "log_softmax_bp" row and
// NormContract.cpp's logSoftmaxBpProgram comment first: this op's first two
// row-level folds (max, sum-of-exp) already run through the declared
// softmaxRowBlock() tree inside the reused helpers::softmax call; only this
// op's OWN third row-level fold (sum_axis(gradO)) is new here, and it now
// resolves the SAME softmaxRowBlock() tree via RowBlockFold.h's rowBlockFold
// -- not the generic per-TAD NDArray::reduceAlongDimension this op's CPU math
// used before (still the real native CUDA execution, unchanged, in
// helpers/cuda/log_softmax_bp.cu). This closes the "two different native
// associations under one declared spec" gap NormContract.cpp's own comment
// flagged as open: every row-level fold in this op now resolves one block.
//
// log_softmax_bp's DECLARE_TYPES allows gradO and gradI/output to carry
// independent float dtypes (ANY for input, which is only read for its VALUES
// by the unchanged helpers::softmax call, never by this file). The dedicated
// kernel below assumes the realistic, KernelSpec-modeled case (gradO and
// gradI share one storage dtype T); a genuine mismatch falls back to
// logSoftmaxBpComposite below, the unchanged, fully dtype-general prior
// implementation for this op's third pass.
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
static inline bool logSoftmaxBpIsDenseC_(NDArray* arr) {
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
static void logSoftmaxBpRunSpinOrParallel_(LongType totalRows, LongType totalWork, Fn&& fn) {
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

// The exact prior native third-pass implementation (byte-identical to the
// NDArray sequence helpers/cuda/log_softmax_bp.cu still runs): kept here,
// unchanged, as the CPU fallback for operand dtype combinations the
// dedicated row kernel below does not cover. gradI already holds s (from the
// helpers::softmax call the caller already made) on entry.
static void logSoftmaxBpComposite(NDArray* gradO, NDArray* gradI, const int dimension) {
  std::vector<sd::LongType> dimVec;
  dimVec.push_back(dimension);
  auto* sumGradOj = gradO->reduceAlongDimension(reduce::Sum, &dimVec, true);

  auto* product = (*gradI) * (*sumGradOj);
  auto* assign = (*gradO) - (*product);
  delete product;
  delete sumGradOj;

  gradI->assign(assign);
  delete assign;
}

template <typename T>
static void logSoftmaxBpRow_(NDArray* gradO, NDArray* gradI, int axis) {
  using AccT = typename simdOps::AggregateType<T>::type;
  const LongType rowLen = gradO->sizeAt(axis);
  if (rowLen <= 0 || gradO->lengthOf() <= 0) return;
  const T* dy = gradO->bufferAsT<T>();
  T* sAndOut = gradI->bufferAsT<T>();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::softmaxRowBlock(), rowLen);

  const int normAxis = axis < 0 ? axis + gradO->rankOf() : axis;
  if (normAxis == gradO->rankOf() - 1 && logSoftmaxBpIsDenseC_(gradO) && logSoftmaxBpIsDenseC_(gradI)) {
    const LongType count = gradO->lengthOf() / rowLen;
    logSoftmaxBpRunSpinOrParallel_(count, count * rowLen * 4, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const T* dyRow = dy + row * rowLen;
        T* sRow = sAndOut + row * rowLen;
        const AccT sumAcc = rowBlockFold<AccT>(
            rowLen, block, [&](LongType j) { return static_cast<AccT>(dyRow[j]); });
        const T sumGradOjT = static_cast<T>(sumAcc);
        const AccT sumGradOjAcc = static_cast<AccT>(sumGradOjT);
        for (LongType j = 0; j < rowLen; ++j) {
          const AccT sj = static_cast<AccT>(sRow[j]);
          const T productT = static_cast<T>(sj * sumGradOjAcc);
          sRow[j] = static_cast<T>(static_cast<AccT>(dyRow[j]) - static_cast<AccT>(productT));
        }
      }
    });
    return;
  }

  auto gradOPack = ConstantTadHelper::getInstance().tadForDimensions(gradO->shapeInfo(), static_cast<LongType>(axis));
  auto gradIPack = ConstantTadHelper::getInstance().tadForDimensions(gradI->shapeInfo(), static_cast<LongType>(axis));
  const auto* gradOOffsets = gradOPack->primaryOffsets();
  const auto* gradIOffsets = gradIPack->primaryOffsets();
  const LongType count = gradOPack->numberOfTads();
  const LongType dyStride = gradO->strideAt(axis);
  const LongType sStride = gradI->strideAt(axis);
  logSoftmaxBpRunSpinOrParallel_(count, count * rowLen * 4, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const T* dyRow = dy + gradOOffsets[row];
      T* sRow = sAndOut + gradIOffsets[row];
      const AccT sumAcc = rowBlockFold<AccT>(
          rowLen, block, [&](LongType j) { return static_cast<AccT>(dyRow[j * dyStride]); });
      const T sumGradOjT = static_cast<T>(sumAcc);
      const AccT sumGradOjAcc = static_cast<AccT>(sumGradOjT);
      for (LongType j = 0; j < rowLen; ++j) {
        const AccT sj = static_cast<AccT>(sRow[j * sStride]);
        const T productT = static_cast<T>(sj * sumGradOjAcc);
        sRow[j * sStride] = static_cast<T>(static_cast<AccT>(dyRow[j * dyStride]) - static_cast<AccT>(productT));
      }
    }
  });
}

void logSoftmaxBp(LaunchContext* context, NDArray* input, NDArray* gradO, NDArray* gradI, const int dimension) {
  // s := softmax(input), via the existing, already row-block-compliant fused
  // forward kernel. Unchanged -- manages its own primary-use prepare/register.
  helpers::softmax(context, input, gradI, dimension);

  NDArray::preparePrimaryUse({gradI}, {gradO});
  // The row kernel walks gradO and gradI as aligned TADs along `dimension`, so it needs both in one shape.
  // gradO may legally be broadcastable to the input instead -- the loss seed for a non-scalar loss is a
  // scalar one -- and the composite broadcasts it (helpers/cuda/log_softmax_bp.cu states the same rule).
  const bool aligned = gradO->isSameShape(gradI);
  if (aligned && gradO->dataType() == gradI->dataType()) {
    BUILD_SINGLE_SELECTOR(gradI->dataType(), logSoftmaxBpRow_, (gradO, gradI, dimension), SD_FLOAT_TYPES);
  } else {
    logSoftmaxBpComposite(gradO, gradI, dimension);
  }
  NDArray::registerPrimaryUse({gradI}, {gradO});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
