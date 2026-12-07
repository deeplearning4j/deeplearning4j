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
// Dual RoPE (Gemma 4) CPU implementation
//

#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/dual_rope.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <system/Environment.h>
#include <algorithm>
#include <type_traits>
#include <vector>

#if NOT_EXCLUDED(OP_dual_rope)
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
static void dualRopeRunSpinOrParallel_(LongType totalTasks, LongType totalWork, Fn&& fn) {
  if (totalTasks <= 0) return;
  const int envMax = std::max(1, sd::Environment::getInstance().maxMasterThreads());
  const int physMax = std::min(16, envMax);
  if (totalTasks <= 1 || physMax <= 1 || totalWork < 4096) {
    fn(0, totalTasks);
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
  if (totalWork < 131072) {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuDecodeSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 4096)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuDecodeSpinTasks(workers, spinFn, &ctx)) return;
    }
  } else {
    const int cap = std::min(physMax, std::max(1, sd::detail::cpuWideSpinPoolMaxThreads()));
    const int workers = static_cast<int>(std::min<LongType>(
        {totalTasks, static_cast<LongType>(cap), std::max<LongType>(2, totalWork / 16384)}));
    if (workers > 1) {
      SpinCtx ctx{&fn, totalTasks, workers};
      if (sd::detail::tryRunCpuWideSpinTasks(workers, spinFn, &ctx)) return;
    }
  }
  auto work = PRAGMA_THREADS_FOR { fn(start, stop); };
  samediff::Threads::parallel_for(work, 0, totalTasks, 1, std::min<LongType>(totalTasks, physMax));
}
}  // namespace

// The frequency, the angle, its cos / sin and the pair rotation run in the EXACT_DOUBLE_OR_FLOAT32 accumulator over
// the data T and the position storage P (kernelspec/AccumulatorPolicyTypes.h) -- fused_mrope's rotation contract.
// P is the position tensor's own type, or INT64 for the iArg offset: a 32/64-bit integer or DOUBLE position
// takes DOUBLE (float would round a position past 2^24), a narrower one stays FLOAT32. cuda/dual_rope.cu and the
// selected-frequency branch of kernelspec/RotationContract.h take the same accumulator. The result converts into T
// once, at the store.
template <typename T, typename P>
static void dualRoPE_(NDArray* input, NDArray* output, int attentionType, LongType basePosition,
                      double localFreqBase, double globalFreqBase,
                      double localFreqScale, double globalFreqScale) {
  using AccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

  // Input shape: [batch, seq_len, num_heads, head_dim]
  const LongType batch    = input->sizeAt(0);
  const LongType seqLen   = input->sizeAt(1);
  const LongType numHeads = input->sizeAt(2);
  const LongType headDim  = input->sizeAt(3);
  const LongType halfDim  = headDim / 2;

  if (batch <= 0 || seqLen <= 0 || numHeads <= 0 || halfDim <= 0) return;

  // Select freq_base and freq_scale based on attention type
  const AccT freqBase  = static_cast<AccT>((attentionType == 0) ? localFreqBase : globalFreqBase);
  const AccT freqScale = static_cast<AccT>((attentionType == 0) ? localFreqScale : globalFreqScale);
  const AccT headDimAcc = static_cast<AccT>(headDim);

  const T* x = input->bufferAsT<T>();
  T* z = output->bufferAsT<T>();

  // Strides for input and output
  const LongType xStride0 = input->strideAt(0);   // batch stride
  const LongType xStride1 = input->strideAt(1);   // seq stride
  const LongType xStride2 = input->strideAt(2);   // head stride
  const LongType xStride3 = input->strideAt(3);   // dim stride

  const LongType zStride0 = output->strideAt(0);
  const LongType zStride1 = output->strideAt(1);
  const LongType zStride2 = output->strideAt(2);
  const LongType zStride3 = output->strideAt(3);

  const bool unitDim = (xStride3 == 1 && zStride3 == 1);

  // Precompute per-dim selected frequencies once (0-ULP identical to per-element calls).
  std::vector<AccT> invFreq(static_cast<size_t>(halfDim));
  for (LongType i = 0; i < halfDim; ++i) {
    invFreq[static_cast<size_t>(i)] =
        ropeSelectedFrequency<AccT>(freqBase, freqScale, static_cast<AccT>(i), headDimAcc);
  }
  const AccT* invFreqPtr = invFreq.data();

  // Cos/sin depend only on (s, i), never on batch or head. Precompute the full table when it fits in L3.
  const LongType trigElems = seqLen * halfDim;
  if (trigElems <= 262144) {
    std::vector<AccT> cosTable(static_cast<size_t>(trigElems));
    std::vector<AccT> sinTable(static_cast<size_t>(trigElems));
    AccT* cosPtr = cosTable.data();
    AccT* sinPtr = sinTable.data();

    dualRopeRunSpinOrParallel_(seqLen, trigElems * 8, [=](LongType start, LongType stop) {
      for (LongType s = start; s < stop; ++s) {
        const AccT pos = static_cast<AccT>(basePosition + s);
        AccT* cRow = cosPtr + s * halfDim;
        AccT* sRow = sinPtr + s * halfDim;
        for (LongType i = 0; i < halfDim; ++i) {
          const AccT angle = pos * invFreqPtr[i];
          cRow[i] = sd::math::sd_cos<AccT, AccT>(angle);
          sRow[i] = sd::math::sd_sin<AccT, AccT>(angle);
        }
      }
    });

    const LongType outerSize = batch * seqLen * numHeads;
    const LongType seqHeads = seqLen * numHeads;
    dualRopeRunSpinOrParallel_(outerSize, outerSize * halfDim * 2, [=](LongType start, LongType stop) {
      for (LongType idx = start; idx < stop; ++idx) {
        const LongType b = idx / seqHeads;
        const LongType rem = idx % seqHeads;
        const LongType s = rem / numHeads;
        const LongType h = rem % numHeads;

        const T* xPtr = x + b * xStride0 + s * xStride1 + h * xStride2;
        T* zPtr = z + b * zStride0 + s * zStride1 + h * zStride2;
        const AccT* cRow = cosPtr + s * halfDim;
        const AccT* sRow = sinPtr + s * halfDim;

        if (unitDim) {
          for (LongType i = 0; i < halfDim; ++i) {
            AccT first, second;
            ropeRotatePair<AccT>(static_cast<AccT>(xPtr[2 * i]), static_cast<AccT>(xPtr[2 * i + 1]),
                                 cRow[i], sRow[i], first, second);
            zPtr[2 * i]     = static_cast<T>(first);
            zPtr[2 * i + 1] = static_cast<T>(second);
          }
        } else {
          for (LongType i = 0; i < halfDim; ++i) {
            AccT first, second;
            ropeRotatePair<AccT>(static_cast<AccT>(xPtr[2 * i * xStride3]),
                                 static_cast<AccT>(xPtr[(2 * i + 1) * xStride3]),
                                 cRow[i], sRow[i], first, second);
            zPtr[2 * i * zStride3]       = static_cast<T>(first);
            zPtr[(2 * i + 1) * zStride3] = static_cast<T>(second);
          }
        }
      }
    });
  } else {
    // Very long sequence: compute cos/sin once per (b, s) and reuse across all heads.
    const LongType bsTotal = batch * seqLen;
    dualRopeRunSpinOrParallel_(bsTotal, bsTotal * numHeads * halfDim * 2, [=](LongType start, LongType stop) {
      static thread_local std::vector<AccT> tlCos;
      static thread_local std::vector<AccT> tlSin;
      if (static_cast<LongType>(tlCos.size()) < halfDim) {
        tlCos.resize(static_cast<size_t>(halfDim));
        tlSin.resize(static_cast<size_t>(halfDim));
      }
      AccT* cRow = tlCos.data();
      AccT* sRow = tlSin.data();

      for (LongType bs = start; bs < stop; ++bs) {
        const LongType b = bs / seqLen;
        const LongType s = bs % seqLen;
        const AccT pos = static_cast<AccT>(basePosition + s);
        for (LongType i = 0; i < halfDim; ++i) {
          const AccT angle = pos * invFreqPtr[i];
          cRow[i] = sd::math::sd_cos<AccT, AccT>(angle);
          sRow[i] = sd::math::sd_sin<AccT, AccT>(angle);
        }
        const T* xBS = x + b * xStride0 + s * xStride1;
        T* zBS = z + b * zStride0 + s * zStride1;
        for (LongType h = 0; h < numHeads; ++h) {
          const T* xPtr = xBS + h * xStride2;
          T* zPtr = zBS + h * zStride2;
          if (unitDim) {
            for (LongType i = 0; i < halfDim; ++i) {
              AccT first, second;
              ropeRotatePair<AccT>(static_cast<AccT>(xPtr[2 * i]), static_cast<AccT>(xPtr[2 * i + 1]),
                                   cRow[i], sRow[i], first, second);
              zPtr[2 * i]     = static_cast<T>(first);
              zPtr[2 * i + 1] = static_cast<T>(second);
            }
          } else {
            for (LongType i = 0; i < halfDim; ++i) {
              AccT first, second;
              ropeRotatePair<AccT>(static_cast<AccT>(xPtr[2 * i * xStride3]),
                                   static_cast<AccT>(xPtr[(2 * i + 1) * xStride3]),
                                   cRow[i], sRow[i], first, second);
              zPtr[2 * i * zStride3]       = static_cast<T>(first);
              zPtr[(2 * i + 1) * zStride3] = static_cast<T>(second);
            }
          }
        }
      }
    });
  }
}

static void dualRoPEAt(NDArray* input, NDArray* output, int attentionType, DataType positionType,
                       LongType basePosition, double localFreqBase, double globalFreqBase,
                       double localFreqScale, double globalFreqScale) {
  NDArray::preparePrimaryUse({output}, {input});

  // The kernel writes T: an output of another float type (DECLARE_TYPES admits any) receives the dense T result
  // assigned into it, Z(T(rotated)), never T elements written into its buffer (dense_staging.h).
  NDArray* staged = denseOutputInType(output, input->dataType(), input->getContext());
  BUILD_DOUBLE_SELECTOR(input->dataType(), positionType, dualRoPE_,
                        (input, staged, attentionType, basePosition,
                         localFreqBase, globalFreqBase, localFreqScale, globalFreqScale),
                        SD_FLOAT_TYPES, SD_NUMERIC_TYPES);
  finishStagedOutput(staged, output);

  NDArray::registerPrimaryUse({output}, {input});
}

void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              int attentionType, LongType positionOffset,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  // The static offset is the op's 64-bit iArg: its storage is INT64.
  dualRoPEAt(input, output, attentionType, DataType::INT64, positionOffset,
             localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
}

void dualRoPE(LaunchContext* context, NDArray* input, NDArray* output,
              NDArray* positionArr, int attentionType,
              double localFreqBase, double globalFreqBase,
              double localFreqScale, double globalFreqScale) {
  // CPU: the position tensor is host-accessible; it is read in its own numeric
  // type as the full 64-bit position (same pattern as helpers::fusedRoPE in
  // fused_llm_ops.cpp), never through the int iArg form.
  if (!(positionArr->isScalar() || positionArr->lengthOf() == 1)) {
    THROW_EXCEPTION("dualRoPE: positionArr must be a scalar or single-element tensor");
  }
  const LongType basePosition = positionArr->e<LongType>(0);

  dualRoPEAt(input, output, attentionType, positionArr->dataType(), basePosition,
             localFreqBase, globalFreqBase, localFreqScale, globalFreqScale);
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
