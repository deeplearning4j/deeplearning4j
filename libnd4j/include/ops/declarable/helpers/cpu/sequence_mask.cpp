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
//  @author GS <sgazeos@gmail.com>
//
//  mask[..., j] = j < lengths[...], every element written (true or false). The lengths are read through their own
//  shape and strides and the mask is written through its own strides (views, F order); a negative length gives an
//  all-false row (a signed 64 bit comparison for the signed types, an unsigned 64 bit one for the unsigned types).
//
#include <execution/Threads.h>
#include <helpers/shape.h>
#include <ops/declarable/helpers/segment_semantics.h>
#include <ops/declarable/helpers/sequence_mask.h>
#include <system/Environment.h>

#include <algorithm>
#include <type_traits>

#if NOT_EXCLUDED(OP_sequence_mask)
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
static inline bool smIsDenseC_(NDArray* arr) {
  if (arr == nullptr || arr->isEmpty()) return false;
  if (arr->ordering() != 'c') return false;
  return shape::strideDescendingCAscendingF(const_cast<LongType*>(arr->shapeInfo()));
}

static void smRunSpinOrParallelImpl_(LongType rows, LongType totalElems,
                                     void (*fn)(void*, LongType, LongType), void* ctx) {
  if (rows <= 0) return;
  if (rows <= 1 || totalElems <= 8192) {
    fn(ctx, 0, rows);
    return;
  }
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  struct SpinCtx {
    void (*fn)(void*, LongType, LongType);
    void* ctx;
    LongType total;
    int workers;
  };
  auto spinFn = +[](int taskId, void* raw) {
    const auto* c = static_cast<const SpinCtx*>(raw);
    const LongType base = c->total / c->workers;
    const LongType rem = c->total % c->workers;
    const LongType st = taskId * base + (taskId < rem ? taskId : rem);
    const LongType en = st + base + (taskId < rem ? 1 : 0);
    if (st < en) c->fn(c->ctx, st, en);
  };
  if (totalElems <= 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {rows, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 8192)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, rows, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &sctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {rows, static_cast<LongType>(cap), std::max<LongType>(2, totalElems / 32768)}));
    if (workers > 1) {
      SpinCtx sctx{fn, ctx, rows, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &sctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(ctx, start, stop); };
  samediff::Threads::parallel_for(work, 0, rows, 1, std::min<LongType>(rows, physMax));
}

template <typename Fn>
static inline void smRunSpinOrParallel_(LongType rows, LongType totalElems, Fn&& fn) {
  using FnT = typename std::remove_reference<Fn>::type;
  auto thunk = [](void* raw, LongType s, LongType e) { (*static_cast<FnT*>(raw))(s, e); };
  smRunSpinOrParallelImpl_(rows, totalElems, thunk, &fn);
}

template <typename I>
static inline LongType clampMaskSplit_(I length, LongType width) {
  if constexpr (std::is_signed<I>::value) {
    const LongType v = static_cast<LongType>(length);
    if (v <= 0) return 0;
    return v >= width ? width : v;
  } else {
    const UnsignedLong v = static_cast<UnsignedLong>(length);
    return v >= static_cast<UnsignedLong>(width) ? width : static_cast<LongType>(v);
  }
}
}  // namespace

template <typename I, typename B>
static void sequenceMask_(NDArray* input, NDArray* output, LongType width) {
  const LongType rows = input->lengthOf();
  if (rows == 0 || width <= 0) return;
  const I* lengths = input->bufferAsT<I>();
  B* mask = output->bufferAsT<B>();
  const LongType inRank = input->rankOf();
  const LongType* inShape = shape::shapeOf(input->shapeInfo());
  const LongType* inStride = shape::stride(input->shapeInfo());
  const LongType outRank = output->rankOf();
  const LongType* outStride = shape::stride(output->shapeInfo());
  const LongType columnStride = outStride[outRank - 1];
  const B oneVal = static_cast<B>(1.0f);
  const B zeroVal = static_cast<B>(0.0f);

  if (smIsDenseC_(input) && smIsDenseC_(output)) {
    smRunSpinOrParallel_(rows, rows * width, [=](LongType start, LongType stop) {
      for (LongType row = start; row < stop; ++row) {
        const LongType split = clampMaskSplit_<I>(lengths[row], width);
        B* maskRow = mask + row * width;
        if (split > 0) std::fill_n(maskRow, split, oneVal);
        if (split < width) std::fill_n(maskRow + split, width - split, zeroVal);
      }
    });
    return;
  }

  smRunSpinOrParallel_(rows, rows * width, [=](LongType start, LongType stop) {
    for (LongType row = start; row < stop; ++row) {
      const I length = lengths[segment_sem::logicalOffset(row, inRank, inShape, inStride)];
      const LongType split = clampMaskSplit_<I>(length, width);
      B* maskRow = mask + segment_sem::logicalOffset(row, inRank, inShape, outStride);
      if (columnStride == 1) {
        if (split > 0) std::fill_n(maskRow, split, oneVal);
        if (split < width) std::fill_n(maskRow + split, width - split, zeroVal);
      } else {
        for (LongType c = 0; c < split; ++c) maskRow[c * columnStride] = oneVal;
        for (LongType c = split; c < width; ++c) maskRow[c * columnStride] = zeroVal;
      }
    }
  });
}

// The width of the mask is the last dimension of the output (the shape function owns the contract); maxIndex is the
// same number.
void sequenceMask(sd::LaunchContext* context, NDArray* input, NDArray* output, int maxIndex) {
  NDArray::preparePrimaryUse({output}, {input});
  const LongType width = output->sizeAt(output->rankOf() - 1);
  BUILD_DOUBLE_SELECTOR(input->dataType(), output->dataType(), sequenceMask_, (input, output, width), SD_INTEGER_TYPES,
                        SD_COMMON_TYPES_EXTENDED);
  NDArray::registerPrimaryUse({output}, {input});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
