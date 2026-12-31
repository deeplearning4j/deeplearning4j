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
// Fused per-head RMSNorm + RoPE -- CPU implementation (contract: helpers/fused_qk_norm_rope.h).
//
#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_fused_qk_norm_rope)
#include <execution/Threads.h>
#include <graph/kernelspec/ReduceBlock.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/cpu/RowBlockFold.h>
#include <ops/declarable/helpers/fused_qk_norm_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <ops/op_types.h>
#include <system/Environment.h>
#include <system/type_boilerplate.h>
#include <algorithm>
#include <vector>

namespace sd {
namespace detail {
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
namespace ops {
namespace helpers {

// A head row is one logical C-order coordinate over the leading [batch, seq, heads]
// dimensions, placed through the array's own strides (the buffer pointer already
// includes the view's base offset).
static LongType qkNormRopeRowOffset(LongType row, const LongType* info) {
  LongType coords[SD_MAX_RANK];
  LongType offset;
  INDEX2COORDS(row, 3, shape::shapeOf(info), coords);
  COORDS2INDEX(3, shape::stride(info), coords, offset);
  return offset;
}

template <typename T, typename G>
static void fusedQkNormRope_(NDArray* input, NDArray* gamma, NDArray* output, LongType startPosition,
                             const LongType* batchPositions, int ropeType,
                             LongType rotaryDims, double epsilon, double freqBase, double freqScale) {
  // rms_norm's accumulator (cpu/rms_norm.cpp rmsNorm_ with Z = T): FLOAT32 unless T or gamma is DOUBLE.
  using NormAccT = typename simdOps::AggregateType<typename math::promote_type3<T, G, T>::type>::type;
  // fused_rope's accumulator over its T input (cpu/fused_llm_ops.cpp fusedRoPE): FLOAT32 unless T is DOUBLE.
  using RopeAccT = typename simdOps::AggregateType<T>::type;
  const LongType seqLen = input->sizeAt(1), heads = input->sizeAt(2), headDim = input->sizeAt(3);
  const LongType rows = input->sizeAt(0) * seqLen * heads;
  const LongType halfRotate = rotaryDims / 2;
  const LongType xs = input->strideAt(3), zs = output->strideAt(3), gs = gamma->strideAt(0);
  const T* x = input->bufferAsT<T>();
  const G* g = gamma->bufferAsT<G>();
  T* z = output->bufferAsT<T>();
  const LongType* xInfo = input->shapeInfo();
  const LongType* zInfo = output->shapeInfo();
  const kernelspec::ReduceBlock block = kernelspec::resolveReduceBlock(kernelspec::rmsNormRowBlock(), headDim);
  const NormAccT eps = static_cast<NormAccT>(epsilon);
  const RopeAccT base = static_cast<RopeAccT>(freqBase), scale = static_cast<RopeAccT>(freqScale);
  const RopeAccT width = static_cast<RopeAccT>(rotaryDims);

  // Precompute inverse frequency table once instead of calling pow() per (row, pair).
  std::vector<RopeAccT> invFreq(static_cast<size_t>(halfRotate));
  for (LongType p = 0; p < halfRotate; ++p) {
    invFreq[static_cast<size_t>(p)] =
        ropeInverseFrequency<RopeAccT>(base, scale, static_cast<RopeAccT>(p), width);
  }
  const RopeAccT* invFreqPtr = invFreq.data();

  // Precompute cos/sin once per sequence position when all batch rows share one startPosition.
  const bool precomputeTrig =
      batchPositions == nullptr && halfRotate > 0 && seqLen > 0 && seqLen * halfRotate <= 16384;
  std::vector<RopeAccT> cosTable;
  std::vector<RopeAccT> sinTable;
  if (precomputeTrig) {
    cosTable.resize(static_cast<size_t>(seqLen * halfRotate));
    sinTable.resize(static_cast<size_t>(seqLen * halfRotate));
    for (LongType s = 0; s < seqLen; ++s) {
      const RopeAccT position = static_cast<RopeAccT>(startPosition + s);
      RopeAccT* cosRow = cosTable.data() + s * halfRotate;
      RopeAccT* sinRow = sinTable.data() + s * halfRotate;
      for (LongType p = 0; p < halfRotate; ++p) {
        const RopeAccT theta = position * invFreqPtr[p];
        cosRow[p] = math::sd_cos<RopeAccT, RopeAccT>(theta);
        sinRow[p] = math::sd_sin<RopeAccT, RopeAccT>(theta);
      }
    }
  }
  const RopeAccT* cosTablePtr = precomputeTrig ? cosTable.data() : nullptr;
  const RopeAccT* sinTablePtr = precomputeTrig ? sinTable.data() : nullptr;

  const bool xDenseC = xs == 1 && input->strideAt(2) == headDim && input->strideAt(1) == heads * headDim &&
                       input->strideAt(0) == seqLen * heads * headDim;
  const bool zDenseC = zs == 1 && output->strideAt(2) == headDim && output->strideAt(1) == heads * headDim &&
                       output->strideAt(0) == seqLen * heads * headDim;

  auto runRange = [&](LongType start, LongType stop, LongType increment) {
    for (LongType row = start; row < stop; row += increment) {
      const LongType xo = xDenseC ? row * headDim : qkNormRopeRowOffset(row, xInfo);
      const LongType zo = zDenseC ? row * headDim : qkNormRopeRowOffset(row, zInfo);
      const NormAccT sumSq = rowBlockFold<NormAccT>(headDim, block, [&](LongType i) {
        const NormAccT v = static_cast<NormAccT>(x[xo + i * xs]);
        return v * v;
      });
      const NormAccT inv = NormAccT(1) / math::sd_sqrt<NormAccT, NormAccT>(sumSq / NormAccT(headDim) + eps);
      // rms_norm's output element: x * inv * gamma, stored in T -- the value fused_rope then reads.
      auto normalized = [&](LongType i) {
        return static_cast<T>(static_cast<NormAccT>(x[xo + i * xs]) * inv * static_cast<NormAccT>(g[i * gs]));
      };

      const LongType bs = row / heads;
      const LongType seqIdx = bs % seqLen;
      const LongType batchIdx = bs / seqLen;
      if (precomputeTrig) {
        const RopeAccT* cosRow = cosTablePtr + seqIdx * halfRotate;
        const RopeAccT* sinRow = sinTablePtr + seqIdx * halfRotate;
        for (LongType p = 0; p < halfRotate; ++p) {
          const LongType first = ropeType == 1 ? 2 * p : p;
          const LongType second = ropeType == 1 ? 2 * p + 1 : p + halfRotate;
          RopeAccT a, b;
          ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(normalized(first)), static_cast<RopeAccT>(normalized(second)),
                                   cosRow[p], sinRow[p], a, b);
          z[zo + first * zs] = static_cast<T>(a);
          z[zo + second * zs] = static_cast<T>(b);
        }
      } else {
        const LongType rowStart = batchPositions != nullptr ? batchPositions[batchIdx] : startPosition;
        const RopeAccT position = static_cast<RopeAccT>(rowStart + seqIdx);
        for (LongType p = 0; p < halfRotate; ++p) {
          const RopeAccT theta = position * invFreqPtr[p];
          const LongType first = ropeType == 1 ? 2 * p : p;
          const LongType second = ropeType == 1 ? 2 * p + 1 : p + halfRotate;
          RopeAccT a, b;
          ropeRotatePair<RopeAccT>(static_cast<RopeAccT>(normalized(first)), static_cast<RopeAccT>(normalized(second)),
                                   math::sd_cos<RopeAccT, RopeAccT>(theta), math::sd_sin<RopeAccT, RopeAccT>(theta), a,
                                   b);
          z[zo + first * zs] = static_cast<T>(a);
          z[zo + second * zs] = static_cast<T>(b);
        }
      }
      // fused_rope copies the unrotated tail of its input: rms_norm's stored values.
      for (LongType i = rotaryDims; i < headDim; ++i) z[zo + i * zs] = normalized(i);
    }
  };
  if (rows <= 1 || rows * headDim < 2048) {
    runRange(0, rows, 1);
  } else if (rows * headDim <= 65536) {
    const int numTasks = static_cast<int>(std::min<LongType>(8, rows));
    struct SpinCtx {
      decltype(runRange)* fn;
      LongType rows;
      int numTasks;
    } ctx{&runRange, rows, numTasks};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType r0 = (static_cast<LongType>(taskId) * c->rows) / c->numTasks;
      const LongType r1 = (static_cast<LongType>(taskId + 1) * c->rows) / c->numTasks;
      if (r0 < r1) (*c->fn)(r0, r1, 1);
    };
    if (!sd::detail::tryRunCpuDecodeSpinTasks(numTasks, spinFn, &ctx)) {
      const LongType physThreads = std::min<LongType>(
          8, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
      auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
      samediff::Threads::parallel_tad(func, 0, rows, 1, std::min<LongType>(rows, physThreads));
    }
  } else {
    const LongType physThreads = std::min<LongType>(
        16, std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
    const int nW = static_cast<int>(std::min<LongType>(physThreads, rows));
    bool ranSpin = false;
    if (nW >= 2 && nW <= sd::detail::cpuWideSpinPoolMaxThreads()) {
      struct QkWideCtx {
        decltype(&runRange) fn;
        LongType rows;
        int workers;
      } wctx{&runRange, rows, nW};
      auto spinFn = +[](int taskId, void* raw) {
        auto* c = static_cast<QkWideCtx*>(raw);
        const LongType r0 = (static_cast<LongType>(taskId) * c->rows) / c->workers;
        const LongType r1 = (static_cast<LongType>(taskId + 1) * c->rows) / c->workers;
        if (r0 < r1) (*c->fn)(r0, r1, 1);
      };
      ranSpin = sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &wctx);
    }
    if (!ranSpin) {
      auto func = PRAGMA_THREADS_FOR { runRange(start, stop, increment); };
      samediff::Threads::parallel_tad(func, 0, rows, 1, physThreads);
    }
  }
}

void fusedQkNormRope(LaunchContext* context, NDArray* input, NDArray* gamma, NDArray* position, NDArray* output,
                     LongType positionOffset, int ropeType, LongType rotaryDims, double epsilon, double freqBase,
                     double freqScale) {
  if (input->isEmpty()) return;
  NDArray::preparePrimaryUse({output}, {input, gamma, position});
  const LongType batch = input->sizeAt(0);
  const LongType start = position != nullptr ? position->e<LongType>(0) : positionOffset;
  std::vector<LongType> batchPosVec;
  const LongType* batchPosPtr = nullptr;
  if (position != nullptr && position->lengthOf() > 1 && position->lengthOf() >= batch) {
    batchPosVec.resize(static_cast<size_t>(batch));
    bool allEqual = true;
    for (LongType b = 0; b < batch; ++b) {
      batchPosVec[static_cast<size_t>(b)] = position->e<LongType>(b);
      if (batchPosVec[static_cast<size_t>(b)] != start) allEqual = false;
    }
    if (!allEqual) batchPosPtr = batchPosVec.data();
  }
  BUILD_DOUBLE_SELECTOR(input->dataType(), gamma->dataType(), fusedQkNormRope_,
                        (input, gamma, output, start, batchPosPtr, ropeType, rotaryDims, epsilon, freqBase, freqScale),
                        SD_FLOAT_TYPES, SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input, gamma, position});
}

void fusedQkNormRopePair(LaunchContext* context, NDArray* query, NDArray* key, NDArray* gammaQ, NDArray* gammaK,
                         NDArray* position, NDArray* queryOut, NDArray* keyOut, LongType positionOffset, int ropeType,
                         LongType rotaryDims, double epsilon, double freqBase, double freqScale) {
  fusedQkNormRope(context, query, gammaQ, position, queryOut, positionOffset, ropeType, rotaryDims, epsilon, freqBase,
                  freqScale);
  fusedQkNormRope(context, key, gammaK, position, keyOut, positionOffset, ropeType, rotaryDims, epsilon, freqBase,
                  freqScale);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
