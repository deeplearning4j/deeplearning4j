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

//
// @author Adam Gibson
//
// CPU implementation of Multimodal Rotary Position Embedding (M-RoPE).
// Used in Qwen3-VL and Qwen2.5-VL for video/image+text transformer models.
//
// M-RoPE as HF transformers defines it (matches cuda/fused_mrope.cu): element p < head_dim/2 pairs with p +
// head_dim/2, and pair p rotates by position * 1/freqBase^(2p/head_dim). The sections count pairs and sum to
// head_dim/2; mropeStreamOfPair picks the temporal, height or width position for pair p in either layout. The
// frequency, the pair rotation and the stream choice come from rotary_embedding_math.h, which states the
// RotationContract.h programs every lane emits.
//

#include <ops/declarable/helpers/dense_staging.h>
#include <ops/declarable/helpers/fused_llm_ops.h>
#include <ops/declarable/helpers/rotary_embedding_math.h>
#include <array/NDArray.h>
#include <execution/Threads.h>
#include <graph/kernelspec/AccumulatorPolicyTypes.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <system/Environment.h>
#include <system/op_boilerplate.h>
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

namespace {

template <typename Fn>
static void mropeRunSpinOrParallel_(LongType numItems, LongType workElems, Fn&& runRange) {
  if (numItems <= 0) return;
  if (numItems == 1 || workElems < 2048) {
    runRange(0, numItems);
    return;
  }
  const bool preferWide = workElems > 65536;
  const LongType physMax = std::min<LongType>(
      preferWide ? 16 : 8,
      std::max<LongType>(1, static_cast<LongType>(sd::Environment::getInstance().maxMasterThreads())));
  const int nW = static_cast<int>(std::min<LongType>(physMax, numItems));
  if (nW >= 2) {
    struct SpinCtx {
      Fn* fn;
      LongType total;
      int workers;
    } ctx{&runRange, numItems, nW};
    auto spinFn = +[](int taskId, void* raw) {
      auto* c = static_cast<SpinCtx*>(raw);
      const LongType r0 = (static_cast<LongType>(taskId) * c->total) / c->workers;
      const LongType r1 = (static_cast<LongType>(taskId + 1) * c->total) / c->workers;
      if (r0 < r1) (*c->fn)(r0, r1);
    };
    const bool ran = preferWide
                         ? (nW <= sd::detail::cpuWideSpinPoolMaxThreads() &&
                            sd::detail::tryRunCpuWideSpinTasks(nW, spinFn, &ctx))
                         : sd::detail::tryRunCpuDecodeSpinTasks(nW, spinFn, &ctx);
    if (ran) return;
  }
  auto work = PRAGMA_THREADS_FOR { runRange(start, stop); };
  samediff::Threads::parallel_tad(work, 0, numItems, 1, std::min<LongType>(numItems, physMax));
}

}  // namespace

// The frequency, the angle, its cos / sin and the pair rotation run in AccT, the EXACT_DOUBLE_OR_FLOAT32
// accumulator over every storage the kernel reads -- the data T and the positions P
// (kernelspec/AccumulatorPolicyTypes.h) -- the accumulator cuda/fused_mrope.cu takes and RotationContract.h's
// sectioned computationType states. A position is read in its own storage P and converted once, into the angle
// product, exactly: a 32/64-bit integer position, which float would round past 2^24, makes AccT double. The
// result converts into T once, at the store.
template <typename T, typename P>
using MRopeAccT = kernelspec::ExactDoubleOrFloat32AccT<T, P>;

// The loops below index their operands as dense row-major arrays of one type: an operand that is a stepped view, an
// F-ordered or permuted array (the strides decide whether an array is dense row-major: the order flag does not, and a
// view's offset is already in bufferAsT()), or of another type, goes through a dense copy (denseInType /
// denseOutputInType, ops/declarable/helpers/dense_staging.h).

template <typename T, typename P>
static void fusedMRoPE_(
    NDArray* input, NDArray* posT, NDArray* posH, NDArray* posW,
    NDArray* output,
    int sectionT, int sectionH, int sectionW,
    bool interleaved, double freqBase) {
  using AccT = MRopeAccT<T, P>;

  const LongType batch   = input->sizeAt(0);
  const LongType seq     = input->sizeAt(1);
  const LongType heads   = input->sizeAt(2);
  const LongType headDim = input->sizeAt(3);
  const LongType halfDim = static_cast<LongType>(sectionT) + sectionH + sectionW;
  const LongType rotaryDim = halfDim * 2;
  const LongType totalTokens = batch * seq;
  const LongType totalElems = totalTokens * heads * headDim;

  if (posT->dataType() != posH->dataType() || posT->dataType() != posW->dataType()) {
    THROW_EXCEPTION("fusedMRoPE requires position tensors to have matching data types");
  }
  if (totalTokens == 0 || heads == 0 || halfDim == 0) return;

  const auto* in   = input->bufferAsT<T>();
  auto*       out  = output->bufferAsT<T>();
  const P* streams[3] = {posT->bufferAsT<P>(), posH->bufferAsT<P>(), posW->bufferAsT<P>()};
  const AccT frequencyBase = static_cast<AccT>(freqBase);
  const AccT unitScale = static_cast<AccT>(1);
  const AccT width = static_cast<AccT>(rotaryDim);

  // Precompute pair stream selection and inverse frequency once instead of calling pow() per (b, s, h, p).
  std::vector<AccT> invFreq(static_cast<size_t>(halfDim));
  std::vector<uint8_t> pairStream(static_cast<size_t>(halfDim));
  for (LongType p = 0; p < halfDim; ++p) {
    pairStream[static_cast<size_t>(p)] =
        static_cast<uint8_t>(mropeStreamOfPair(p, sectionT, sectionH, sectionW, interleaved));
    invFreq[static_cast<size_t>(p)] =
        ropeInverseFrequency<AccT>(frequencyBase, unitScale, static_cast<AccT>(p), width);
  }
  const AccT* invFreqPtr = invFreq.data();
  const uint8_t* pairStreamPtr = pairStream.data();

  // Compute cos/sin once per token (shared across all heads) instead of per head.
  if (totalTokens == 1 && heads >= 2) {
    std::vector<AccT> cosBuf(static_cast<size_t>(halfDim));
    std::vector<AccT> sinBuf(static_cast<size_t>(halfDim));
    const AccT posVals[3] = {static_cast<AccT>(streams[0][0]), static_cast<AccT>(streams[1][0]),
                             static_cast<AccT>(streams[2][0])};
    for (LongType p = 0; p < halfDim; ++p) {
      const AccT angle = posVals[pairStreamPtr[p]] * invFreqPtr[p];
      cosBuf[static_cast<size_t>(p)] = math::sd_cos<AccT, AccT>(angle);
      sinBuf[static_cast<size_t>(p)] = math::sd_sin<AccT, AccT>(angle);
    }
    const AccT* cosPtr = cosBuf.data();
    const AccT* sinPtr = sinBuf.data();
    mropeRunSpinOrParallel_(heads, totalElems, [&](LongType h0, LongType h1) {
      for (LongType h = h0; h < h1; ++h) {
        const LongType base = h * headDim;
        for (LongType p = 0; p < halfDim; ++p) {
          AccT first, second;
          ropeRotatePair<AccT>(static_cast<AccT>(in[base + p]), static_cast<AccT>(in[base + p + halfDim]),
                               cosPtr[p], sinPtr[p], first, second);
          out[base + p] = static_cast<T>(first);
          out[base + p + halfDim] = static_cast<T>(second);
        }
        for (LongType d = rotaryDim; d < headDim; ++d) {
          out[base + d] = in[base + d];
        }
      }
    });
    return;
  }

  mropeRunSpinOrParallel_(totalTokens, totalElems, [&](LongType t0, LongType t1) {
    AccT cosStack[256];
    AccT sinStack[256];
    std::vector<AccT> cosHeap;
    std::vector<AccT> sinHeap;
    AccT* cosPtr = cosStack;
    AccT* sinPtr = sinStack;
    if (halfDim > 256) {
      cosHeap.resize(static_cast<size_t>(halfDim));
      sinHeap.resize(static_cast<size_t>(halfDim));
      cosPtr = cosHeap.data();
      sinPtr = sinHeap.data();
    }
    for (LongType token = t0; token < t1; ++token) {
      const AccT posVals[3] = {static_cast<AccT>(streams[0][token]), static_cast<AccT>(streams[1][token]),
                               static_cast<AccT>(streams[2][token])};
      for (LongType p = 0; p < halfDim; ++p) {
        const AccT angle = posVals[pairStreamPtr[p]] * invFreqPtr[p];
        cosPtr[p] = math::sd_cos<AccT, AccT>(angle);
        sinPtr[p] = math::sd_sin<AccT, AccT>(angle);
      }
      for (LongType h = 0; h < heads; ++h) {
        const LongType base = (token * heads + h) * headDim;
        for (LongType p = 0; p < halfDim; ++p) {
          AccT first, second;
          ropeRotatePair<AccT>(static_cast<AccT>(in[base + p]), static_cast<AccT>(in[base + p + halfDim]),
                               cosPtr[p], sinPtr[p], first, second);
          out[base + p] = static_cast<T>(first);
          out[base + p + halfDim] = static_cast<T>(second);
        }
        for (LongType d = rotaryDim; d < headDim; ++d) {
          out[base + d] = in[base + d];
        }
      }
    }
  });
}

void fusedMRoPE(
    NDArray* originalInput,
    NDArray* originalPosT,
    NDArray* originalPosH,
    NDArray* originalPosW,
    NDArray* originalOutput,
    int sectionT,
    int sectionH,
    int sectionW,
    bool interleaved,
    double freqBase,
    LaunchContext* context) {

  if (originalInput->lengthOf() == 0) return;
  const auto dataType = originalInput->dataType();

  NDArray::preparePrimaryUse({originalOutput}, {originalInput, originalPosT, originalPosH, originalPosW});

  // Dense row-major arrays for the loops: the input and the output in the input's type, each position tensor in its
  // own type.
  NDArray* input = denseInType(originalInput, dataType);
  NDArray* posT = denseInType(originalPosT, originalPosT->dataType());
  NDArray* posH = denseInType(originalPosH, originalPosH->dataType());
  NDArray* posW = denseInType(originalPosW, originalPosW->dataType());
  NDArray* output = denseOutputInType(originalOutput, dataType, context);

  BUILD_DOUBLE_SELECTOR(input->dataType(), posT->dataType(), fusedMRoPE_,
                        (input, posT, posH, posW, output,
                         sectionT, sectionH, sectionW, interleaved, freqBase),
                        SD_FLOAT_TYPES, SD_NUMERIC_TYPES);

  if (output != originalOutput) {
    originalOutput->assign(output);
    delete output;
  }
  if (input != originalInput) delete input;
  if (posT != originalPosT) delete posT;
  if (posH != originalPosH) delete posH;
  if (posW != originalPosW) delete posW;

  NDArray::registerPrimaryUse({originalOutput}, {originalInput, originalPosT, originalPosH, originalPosW});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
