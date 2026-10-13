/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

#include <execution/Threads.h>
#include <ops/declarable/helpers/token_sample.h>
#include <ops/declarable/helpers/sampling_penalties.h>
#include <ops/declarable/helpers/token_sample_semantics.h>
#include <math/templatemath.h>
#include <system/op_boilerplate.h>
#include <algorithm>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace sd {
namespace ops {
namespace helpers {

// Host-side token-mask layout (token_sample.h resolveTokenSampleMask) with the
// mask's primary pointer; throws on a malformed mask (the ops validate first).
static TokenSampleMaskLayout hostMaskLayout(NDArray* mask, LongType rows, LongType vocabSize) {
  TokenSampleMaskLayout layout;
  const char* error = "";
  if (!resolveTokenSampleMask(mask, rows, vocabSize, layout, &error)) THROW_EXCEPTION(error);
  if (mask != nullptr) layout.words = mask->bufferAsT<int32_t>();
  return layout;
}

template <typename T>
static void tokenSample_(NDArray* logits, NDArray* output, NDArray* mask,
                             double temperature, int topK, double topP,
                             LongType seed, LaunchContext* context) {
  auto rank = logits->rankOf();
  LongType batch = 1;
  LongType vocabSize;
  LongType seqLen = 1;

  if (rank == 1) {
    vocabSize = logits->sizeAt(0);
  } else if (rank == 2) {
    batch = logits->sizeAt(0);
    vocabSize = logits->sizeAt(1);
  } else {
    // rank 3: [batch, seqLen, vocabSize]
    batch = logits->sizeAt(0);
    seqLen = logits->sizeAt(1);
    vocabSize = logits->sizeAt(2);
  }

  bool greedy = (temperature <= 0.0 && topK <= 0 && topP <= 0.0);

  // Resolved ONCE per call (never per row/thread): seed<=0 asks for a
  // nondeterministic stream via RandomGenerator's own time-based root. Same
  // rule CUDA and Vulkan use (token_sample_semantics.h).
  const LongType rootSeed = greedy ? 0 : resolveTokenSampleSeed(seed);

  // Exceptions cannot propagate out of an OpenMP parallel region (the runtime
  // calls std::terminate instead), so logits/output must already be
  // host-current with a primary buffer allocated BEFORE entering the loop
  // below, and every per-element access inside it must go through the raw
  // pointer + stride-derived offset computed here, never through e()/p() -
  // those may lazily prepare/sync per call, which both throws from inside the
  // parallel region and races concurrent OpenMP threads on Vulkan.
  if (mask != nullptr) {
    NDArray::preparePrimaryUse({output}, {logits, mask});
  } else {
    NDArray::preparePrimaryUse({output}, {logits});
  }
  // Optional token mask: a cleared column reads as the dtype sentinel
  // (tokenSampleMaskedRead) -- the pick of a masked copy, without the copy.
  const TokenSampleMaskLayout maskLayout = hostMaskLayout(mask, batch, vocabSize);
  const int32_t* maskWords = maskLayout.words;
  const LongType maskRowStride = maskLayout.rowStride;
  const LongType maskWordStride = maskLayout.wordStride;

  const T* logitsBuf = logits->bufferAsT<T>();
  auto logitsStrides = logits->stridesOf();
  LongType logitsBatchStride = 0;
  LongType logitsElemStride;
  LongType logitsRowOffset = 0;
  if (rank == 1) {
    logitsElemStride = logitsStrides[0];
  } else if (rank == 2) {
    logitsBatchStride = logitsStrides[0];
    logitsElemStride = logitsStrides[1];
  } else {
    logitsBatchStride = logitsStrides[0];
    logitsElemStride = logitsStrides[2];
    logitsRowOffset = (seqLen - 1) * logitsStrides[1];
  }

  LongType* outputBuf = output->bufferAsT<LongType>();
  const LongType outputElemStride = output->rankOf() > 0 ? output->stridesOf()[0] : 0;

  // CUDA's accumulator per dtype (token_sample.cu AccType): double for double
  // logits, float for float/half/bfloat16. Every compare and sum below runs in
  // it, so double logits that differ only past float precision rank, tie and
  // weigh exactly as on CUDA and Vulkan (f64 accumulator for f64 storage).
  using AccT = typename std::conditional<std::is_same<T, double>::value, double, float>::type;
  const AccT zero = static_cast<AccT>(0.0);

  if (greedy) {
    // Argmax under the shared greedy tie/absent-candidate rule: ties go to the
    // smaller index, an absent candidate (idx >= vocabSize) never wins. A masked
    // column (tokenSampleIsMasked) is never a candidate, so an all-masked row
    // returns vocabSize (CUDA greedyArgmaxKernel / greedyArgmaxMergeKernel).
    //
    // Each row is split into fixed-size column chunks, and the (row, chunk) work
    // items run across the thread pool, so decode batch 1 uses every worker
    // instead of one serial scan of a 50k-260k row. The chunk partials then fold
    // per row under greedyTakeOther, which is order-independent, so the token
    // equals the serial scan for every chunking and thread count.
    constexpr LongType kGreedyChunkColumns = 16384;
    const LongType chunks = vocabSize > kGreedyChunkColumns
                                ? (vocabSize + kGreedyChunkColumns - 1) / kGreedyChunkColumns
                                : 1;
    std::vector<AccT> partialVal(static_cast<size_t>(batch * chunks));
    std::vector<LongType> partialIdx(static_cast<size_t>(batch * chunks));

    auto scanChunks = PRAGMA_THREADS_FOR {
      for (auto item = start; item < stop; item += increment) {
        const LongType b = item / chunks;
        const LongType chunk = item % chunks;
        const LongType logitsBase = b * logitsBatchStride + logitsRowOffset;
        const LongType begin = chunk * kGreedyChunkColumns;
        const LongType end = std::min<LongType>(vocabSize, begin + kGreedyChunkColumns);
        AccT maxVal = -std::numeric_limits<AccT>::infinity();
        LongType maxIdx = vocabSize;
        for (LongType v = begin; v < end; v++) {
          const AccT val = tokenSampleMaskedRead<T, AccT>(
              logitsBuf[logitsBase + v * logitsElemStride],
              tokenSampleMaskAllows(maskWords, b * maskRowStride, maskWordStride, v));
          if (!tokenSampleIsMasked<T>(val) && greedyTakeOther<AccT>(maxVal, maxIdx, val, v, vocabSize)) {
            maxVal = val;
            maxIdx = v;
          }
        }
        partialVal[item] = maxVal;
        partialIdx[item] = maxIdx;
      }
    };
    samediff::Threads::parallel_for(scanChunks, 0, batch * chunks);

    for (LongType b = 0; b < batch; b++) {
      AccT maxVal = -std::numeric_limits<AccT>::infinity();
      LongType maxIdx = vocabSize;
      for (LongType chunk = 0; chunk < chunks; chunk++) {
        const LongType item = b * chunks + chunk;
        if (greedyTakeOther<AccT>(maxVal, maxIdx, partialVal[item], partialIdx[item], vocabSize)) {
          maxVal = partialVal[item];
          maxIdx = partialIdx[item];
        }
      }
      outputBuf[b * outputElemStride] = maxIdx;
    }

    output->tickWriteHost();
    NDArray::registerPrimaryUse({output}, {logits});
    output->syncToDevice();
    return;
  }

  PRAGMA_OMP_PARALLEL_FOR
  for (LongType b = 0; b < batch; b++) {
    const LongType logitsBase = b * logitsBatchStride + logitsRowOffset;

    {
      // Full sampling pipeline: temperature -> topK -> softmax -> topP -> sample
      std::vector<AccT> logitsVec(vocabSize);
      // Masked columns (tokenSampleIsMasked on the raw logit, before
      // temperature) weigh EXACTLY 0 and are never kept or sampled -- the
      // clamped sd_exp would give them exp(-88) and a u == 0 draw could pick one.
      std::vector<char> masked(vocabSize);
      for (LongType v = 0; v < vocabSize; v++) {
        logitsVec[v] = tokenSampleMaskedRead<T, AccT>(
            logitsBuf[logitsBase + v * logitsElemStride],
            tokenSampleMaskAllows(maskWords, b * maskRowStride, maskWordStride, v));
        masked[v] = tokenSampleIsMasked<T>(logitsVec[v]) ? 1 : 0;
      }

      // Temperature scaling: multiply by the inverse temperature (correctly
      // rounded everywhere), never divide — see tokenSampleInverseTemperature.
      // The f32 factor is widened to AccT once, as CUDA's invTempAcc. The
      // product saturates to the finite AccT range AFTER the mask decision
      // above (tokenSampleTemperatureScale): an unmasked FLOAT -FLT_MAX at
      // temperature < 1 stays -FLT_MAX, so an all -FLT_MAX row keeps a finite
      // rowMax and samples a real column instead of NaN weights and V. With
      // temperature <= 0 (top-k/top-p only) the factor is 1, so tv is the raw
      // value saturated, exactly CUDA's tv with invTemp = 1.
      {
        const AccT invTemp = static_cast<AccT>(tokenSampleInverseTemperature(temperature));
        PRAGMA_OMP_PARALLEL_FOR_SIMD
        for (LongType v = 0; v < vocabSize; v++) {
          logitsVec[v] = tokenSampleTemperatureScale<AccT>(logitsVec[v], invTemp);
        }
      }

      // TopK filtering: exact k-th largest tv with ties kept. threshold is the
      // k-th largest value after the partial sort below; every token whose tv
      // equals the threshold survives even past position k. A masked tv is
      // below every unmasked tv, so counting masked columns here cannot move
      // the threshold of the unmasked survivors.
      std::vector<int> indices(vocabSize);
      std::iota(indices.begin(), indices.end(), 0);

      const bool topKActive = topK > 0 && topK < vocabSize;
      AccT topKThreshold = -std::numeric_limits<AccT>::infinity();
      if (topKActive) {
        std::partial_sort(indices.begin(), indices.begin() + topK, indices.end(),
                         [&](int a, int b2) { return logitsVec[a] > logitsVec[b2]; });
        topKThreshold = logitsVec[indices[topK - 1]];
      }

      // Softmax. A top-k-dropped or masked column gets weight exactly 0, as on
      // CUDA and Vulkan (their isKept gate). Exponentiating instead would leave
      // it sd_exp(-88) ~ 6e-39 > 0, i.e. still sampleable.
      AccT maxLogit = *std::max_element(logitsVec.begin(), logitsVec.end());
      AccT sumExp = zero;
      for (LongType v = 0; v < vocabSize; v++) {
        const bool dropped = masked[v] != 0 || (topKActive && logitsVec[v] < topKThreshold);
        logitsVec[v] = dropped ? zero : sd::math::sd_exp<AccT, AccT>(logitsVec[v] - maxLogit);
        sumExp += logitsVec[v];
      }
      // An all-masked row keeps no mass: nothing to normalize, nothing kept.
      if (sumExp > zero) {
        PRAGMA_OMP_PARALLEL_FOR_SIMD
        for (LongType v = 0; v < vocabSize; v++) logitsVec[v] /= sumExp;
      }

      // TopP (nucleus) filtering: smallest descending prefix whose mass
      // reaches topP * keptMass; the boundary weight is the cutoff and ties
      // at that weight are kept (not just the sorted-prefix positions). topP
      // enters as CUDA's topPAcc = (AccT)(float)topP.
      const AccT topPAcc = static_cast<AccT>(static_cast<float>(topP));
      if (topPAcc > zero && topPAcc < static_cast<AccT>(1.0) && sumExp > zero) {
        std::sort(indices.begin(), indices.end(),
                 [&](int a, int b2) { return logitsVec[a] > logitsVec[b2]; });
        AccT cumProb = zero;
        AccT cutoffWeight = static_cast<AccT>(-1.0);
        for (int k = 0; k < vocabSize; k++) {
          AccT w = logitsVec[indices[k]];
          if (!(w > zero)) break;  // beyond the kept (nonzero) survivors
          cumProb += w;
          if (cumProb >= topPAcc) {
            cutoffWeight = w;
            break;
          }
        }
        if (cutoffWeight >= zero) {
          PRAGMA_OMP_PARALLEL_FOR_SIMD
          for (LongType v = 0; v < vocabSize; v++) {
            if (logitsVec[v] < cutoffWeight) logitsVec[v] = zero;
          }
          // Re-normalize
          sumExp = zero;
          for (LongType v = 0; v < vocabSize; v++) sumExp += logitsVec[v];
          PRAGMA_OMP_PARALLEL_FOR_SIMD
          for (LongType v = 0; v < vocabSize; v++) logitsVec[v] /= sumExp;
        }
      }

      // Sample: the shared multinomial draw and index-order CDF scan. target
      // = u * keptMass; take the first kept token (positive probability, in
      // index order) whose running mass reaches target; fallback is the kept
      // argmax under greedyTakeOther. A masked column has probability 0, so
      // even u == 0 (target 0) cannot select it; nothing kept leaves vocabSize.
      const AccT u = static_cast<AccT>(tokenSampleUniform(rootSeed, b, kTokenSampleDrawTarget));
      AccT keptMass = zero;
      for (LongType v = 0; v < vocabSize; v++) keptMass += logitsVec[v];
      const AccT target = u * keptMass;

      AccT running = zero;
      LongType sampled = vocabSize;
      for (LongType v = 0; v < vocabSize; v++) {
        if (!(logitsVec[v] > zero)) continue;
        running += logitsVec[v];
        if (running >= target) {
          sampled = v;
          break;
        }
      }
      if (sampled >= vocabSize) {
        AccT bestVal = -std::numeric_limits<AccT>::infinity();
        LongType bestIdx = vocabSize;
        for (LongType v = 0; v < vocabSize; v++) {
          if (!(logitsVec[v] > zero)) continue;
          if (greedyTakeOther<AccT>(bestVal, bestIdx, logitsVec[v], v, vocabSize)) {
            bestVal = logitsVec[v];
            bestIdx = v;
          }
        }
        sampled = bestIdx;
      }

      outputBuf[b * outputElemStride] = sampled;
    }
  }

  output->tickWriteHost();
  NDArray::registerPrimaryUse({output}, {logits});
  output->syncToDevice();
}

void tokenSample(NDArray* logits, NDArray* output,
                    double temperature, int topK, double topP,
                    LongType seed, LaunchContext* context) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSample_,
                        (logits, output, nullptr, temperature, topK, topP, seed, context),
                        SD_FLOAT_TYPES);
}

void tokenSampleMasked(NDArray* logits, NDArray* output, NDArray* mask,
                       double temperature, int topK, double topP,
                       LongType seed, LaunchContext* context) {
  BUILD_SINGLE_SELECTOR(logits->dataType(), tokenSample_,
                        (logits, output, mask, temperature, topK, topP, seed, context),
                        SD_FLOAT_TYPES);
}

// Fused copy + token mask (token_sample.h applyTokenSampleMask). Out of place
// every element of `source` lands in `target` and the cleared columns of the
// last sequence position become the sentinel in the same pass; in place only
// the cleared columns are written.
template <typename T>
static void applyTokenSampleMask_(NDArray* source, NDArray* target, NDArray* mask) {
  const int rank = source->rankOf();
  if (rank < 1 || rank > 3) THROW_EXCEPTION("applyTokenSampleMask: logits must be rank 1, 2 or 3");
  const bool inPlace = source == target;
  if (!inPlace && (target->rankOf() != rank || target->dataType() != source->dataType() ||
                   target->lengthOf() != source->lengthOf())) {
    THROW_EXCEPTION("applyTokenSampleMask: source and target must have the same shape and dtype");
  }
  for (int d = 0; d < rank && !inPlace; d++) {
    if (target->sizeAt(d) != source->sizeAt(d)) {
      THROW_EXCEPTION("applyTokenSampleMask: source and target must have the same shape and dtype");
    }
  }
  const LongType batch = rank == 1 ? 1 : source->sizeAt(0);
  const LongType seqLen = rank == 3 ? source->sizeAt(1) : 1;
  const LongType vocabSize = source->sizeAt(rank - 1);
  if (batch <= 0 || seqLen <= 0 || vocabSize <= 0) return;

  // In place the untouched columns keep their values (synchronizeWritables).
  NDArray::preparePrimaryUse({target}, {source, mask}, inPlace);
  const TokenSampleMaskLayout layout = hostMaskLayout(mask, batch, vocabSize);
  const int32_t* words = layout.words;
  const T sentinel = static_cast<T>(-sd::DataTypeUtils::infOrMax<T>());

  const LongType* ss = source->stridesOf();
  const LongType* ts = target->stridesOf();
  const LongType sBatch = rank == 1 ? 0 : ss[0];
  const LongType sSeq = rank == 3 ? ss[1] : 0;
  const LongType sElem = ss[rank - 1];
  const LongType tBatch = rank == 1 ? 0 : ts[0];
  const LongType tSeq = rank == 3 ? ts[1] : 0;
  const LongType tElem = ts[rank - 1];
  const T* src = source->bufferAsT<T>();
  T* dst = target->bufferAsT<T>();

  if (inPlace) {
    auto maskRows = PRAGMA_THREADS_FOR {
      for (auto b = start; b < stop; b += increment) {
        const LongType base = b * tBatch + (seqLen - 1) * tSeq;
        const LongType maskBase = b * layout.rowStride;
        for (LongType v = 0; v < vocabSize; v++) {
          if (!tokenSampleMaskAllows(words, maskBase, layout.wordStride, v)) dst[base + v * tElem] = sentinel;
        }
      }
    };
    samediff::Threads::parallel_for(maskRows, 0, batch);
  } else {
    auto copyRows = PRAGMA_THREADS_FOR {
      for (auto row = start; row < stop; row += increment) {
        const LongType b = row / seqLen;
        const LongType s = row % seqLen;
        const LongType srcBase = b * sBatch + s * sSeq;
        const LongType dstBase = b * tBatch + s * tSeq;
        const bool last = s == seqLen - 1;
        const LongType maskBase = b * layout.rowStride;
        for (LongType v = 0; v < vocabSize; v++) {
          const bool allowed = !last || tokenSampleMaskAllows(words, maskBase, layout.wordStride, v);
          dst[dstBase + v * tElem] = allowed ? src[srcBase + v * sElem] : sentinel;
        }
      }
    };
    samediff::Threads::parallel_for(copyRows, 0, batch * seqLen);
  }

  target->tickWriteHost();
  NDArray::registerPrimaryUse({target}, {source, mask});
  target->syncToDevice();
}

void applyTokenSampleMask(NDArray* source, NDArray* target, NDArray* mask, LaunchContext* context) {
  if (mask == nullptr) {
    if (source != target) target->assign(source);
    return;
  }
  BUILD_SINGLE_SELECTOR(source->dataType(), applyTokenSampleMask_, (source, target, mask), SD_FLOAT_TYPES);
}

void tokenSampleWithPenalties(NDArray* logits, NDArray* output,
                                 NDArray* inputIds,
                                 double temperature, int topK,
                                 double topP, double minP,
                                 double repPenalty, double freqPenalty,
                                 double presPenalty,
                                 double typicalP,
                                 double xtcProbability, double xtcThreshold,
                                 LongType seed, LaunchContext* context) {
    // Sampling pipeline order (canonical documentation: token_sample.h and
    // token_sample_semantics.h; this is the order every backend — CPU, CUDA,
    // Vulkan — implements):
    //   penalties -> min-p -> typical-p -> xtc -> [tokenSample_: temperature
    //   -> top-k -> softmax -> top-p -> sample]
    // (stop-token suppression runs earlier, in tokenSamplePolicy, before this
    // function is reached.)
    //
    // min-p, typical-p and XTC all run on pre-temperature, pre-softmax logits
    // (each computes its own softmax internally where needed), before
    // tokenSample_ applies temperature/top-k/softmax/top-p/sample. This
    // matches llama.cpp's pipeline placement (typical/min-p/XTC run before
    // temperature, after penalties).

    // Step 1: Apply penalties to logits (in-place)
    if (inputIds != nullptr && (repPenalty != 1.0 || freqPenalty != 0.0 || presPenalty != 0.0)) {
        applyLogitPenalties(logits, inputIds, repPenalty, freqPenalty, presPenalty, context);
    }

    // Step 2: Apply min-p filtering (in-place, uses softmax internally)
    if (minP > 0.0) {
        applyMinPFilter(logits, minP, context);
    }

    // Step 3: Apply typical-p filtering (in-place; computes its own softmax)
    if (typicalP > 0.0 && typicalP < 1.0) {
        applyTypicalPFilter(logits, typicalP, context);
    }

    // Step 4: Apply XTC filter (in-place; stochastic, uses seed)
    if (xtcProbability > 0.0) {
        applyXtcFilter(logits, xtcProbability, xtcThreshold, seed, context);
    }

    // Step 5: Standard sampling (temperature, topK, topP)
    tokenSample(logits, output, temperature, topK, topP, seed, context);
}

static int resolveScalarStrategy(const TokenSampleConfig& config) {
    if (config.strategy == TOKEN_SAMPLE_AUTO) {
        return (config.temperature <= 0.0 || (config.topK <= 1 && config.topP <= 0.0))
               ? TOKEN_SAMPLE_GREEDY : TOKEN_SAMPLE_SAMPLE;
    }
    return config.strategy;
}

static bool shouldSuppressStopTokens(const TokenSampleConfig& config) {
    return config.minNewTokens > 0
        && config.generatedTokenOffset < config.minNewTokens
        && config.stopTokenIds != nullptr
        && config.stopTokenCount > 0;
}

template <typename T>
static void suppressStopTokens_(NDArray* logits, const TokenSampleConfig& config) {
    if (!shouldSuppressStopTokens(config)) return;

    const int rank = logits->rankOf();
    LongType batch = 1;
    LongType vocabSize;
    LongType seqLen = 1;
    if (rank == 1) {
        vocabSize = logits->sizeAt(0);
    } else if (rank == 2) {
        batch = logits->sizeAt(0);
        vocabSize = logits->sizeAt(1);
    } else {
        batch = logits->sizeAt(0);
        seqLen = logits->sizeAt(1);
        vocabSize = logits->sizeAt(2);
    }

    // In-place partial overwrite: the elements this loop does not touch must
    // keep their current values, so logits is a writeList member with
    // synchronizeWritables=true (ensures the primary buffer exists and is
    // current before any element is overwritten below).
    NDArray::preparePrimaryUse({logits}, {}, true);

    T* buf = logits->bufferAsT<T>();
    auto strides = logits->stridesOf();
    LongType batchStride = 0;
    LongType elemStride;
    LongType rowOffset = 0;
    if (rank == 1) {
        elemStride = strides[0];
    } else if (rank == 2) {
        batchStride = strides[0];
        elemStride = strides[1];
    } else {
        batchStride = strides[0];
        elemStride = strides[2];
        rowOffset = (seqLen - 1) * strides[1];
    }

    for (LongType b = 0; b < batch; b++) {
        LongType base = b * batchStride + rowOffset;
        for (int i = 0; i < config.stopTokenCount; i++) {
            int stopId = config.stopTokenIds[i];
            if (stopId >= 0 && stopId < vocabSize) {
                // The dtype mask sentinel -infOrMax<T> (CUDA
                // suppressStopTokensKernel, Vulkan samplerStopSentinel):
                // -inf for float/double, -max for half/bfloat16.
                buf[base + static_cast<LongType>(stopId) * elemStride] =
                    static_cast<T>(-sd::DataTypeUtils::infOrMax<T>());
            }
        }
    }

    logits->tickWriteHost();
    NDArray::registerPrimaryUse({logits}, {});
    logits->syncToDevice();
}

void suppressStopTokens(NDArray* logits, const TokenSampleConfig& config, LaunchContext* context) {
    BUILD_SINGLE_SELECTOR(logits->dataType(), suppressStopTokens_,
                          (logits, config), SD_FLOAT_TYPES);
}

void tokenSamplePolicy(NDArray* logits, NDArray* output,
                       NDArray* inputIds,
                       const TokenSampleConfig& config,
                       TokenSampleResult* result,
                       LaunchContext* context,
                       const graph::GraphCompilationPolicy& /*compilationPolicy: source-built kernels*/) {
    const int strategy = resolveScalarStrategy(config);
    const bool scalar = config.batchMax == 1 && config.windowMax == 1
                        && config.activeBatch == 1 && config.activeWindow == 1;
    if (!scalar || (strategy != TOKEN_SAMPLE_GREEDY && strategy != TOKEN_SAMPLE_SAMPLE)) {
        THROW_EXCEPTION("tokenSamplePolicy: only scalar GREEDY/SAMPLE is implemented until "
                        "autoregressive_decode exposes the ADR 0106 B/W substrate");
    }

    if (result != nullptr) {
        result->selectedToken = -1;
        result->selectedBatch = 0;
        result->selectedWindow = 0;
        result->acceptedCount = 1;
        result->parentBeam = 0;
        result->score = 0.0;
    }

    suppressStopTokens(logits, config, context);

    if (strategy == TOKEN_SAMPLE_GREEDY) {
        tokenSample(logits, output, 0.0, 0, 0.0, config.seed, context);
    } else {
        const bool hasPenalties = inputIds != nullptr
            && (config.repPenalty != 1.0 || config.freqPenalty != 0.0 || config.presPenalty != 0.0);
        const bool hasExtendedSamplers = config.minP > 0.0
            || (config.typicalP > 0.0 && config.typicalP < 1.0)
            || config.xtcProbability > 0.0;
        if (hasPenalties || hasExtendedSamplers) {
            tokenSampleWithPenalties(logits, output, inputIds,
                                     config.temperature, config.topK, config.topP, config.minP,
                                     config.repPenalty, config.freqPenalty, config.presPenalty,
                                     config.typicalP, config.xtcProbability, config.xtcThreshold,
                                     config.seed, context);
        } else {
            tokenSample(logits, output, config.temperature, config.topK, config.topP,
                        config.seed, context);
        }
    }

    if (result != nullptr && output != nullptr && output->lengthOf() > 0) {
        result->selectedToken = output->e<LongType>(0);
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
