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

#include <ops/declarable/helpers/per_layer_embedding.h>
#include <execution/Threads.h>

#if NOT_EXCLUDED(OP_per_layer_embedding)

namespace sd {
namespace ops {
namespace helpers {

// Out-of-range token ids (negative, or >= vocabSize) ZERO-FILL the PLE contribution (ADR 0128,
// the cross-backend gather-family contract; identical to helpers/cuda/per_layer_embedding.cu):
// ple_weight is never read for such a position. Negative ids are not wrapped. vocabSize == 0
// means every id is out-of-range (an empty table is valid).
static SD_INLINE bool tokenRowInRange(const LongType v, const LongType vocabSize) {
  return v >= 0 && v < vocabSize;
}

template <typename T, typename I>
static void perLayerEmbedding_(NDArray* hiddenStates,
                                NDArray* pleWeight,
                                NDArray* tokenIds,
                                NDArray* output,
                                double scale) {
  const LongType batch = hiddenStates->sizeAt(0);
  const LongType seqLen = hiddenStates->sizeAt(1);
  const LongType hiddenDim = hiddenStates->sizeAt(2);
  const LongType vocabSize = pleWeight->sizeAt(0);

  const LongType totalPositions = batch * seqLen;
  if (totalPositions == 0 || hiddenDim == 0) return;

  // bufferAsT() is already shifted to each view's base: only stride-derived relative offsets below.
  const T* hiddenBuf = hiddenStates->bufferAsT<T>();
  const T* pleBuf = pleWeight->bufferAsT<T>();
  const I* tokenBuf = tokenIds->bufferAsT<I>();
  T* outBuf = output->bufferAsT<T>();

  const LongType hiddenStride0 = hiddenStates->strideAt(0);
  const LongType hiddenStride1 = hiddenStates->strideAt(1);
  const LongType hiddenStride2 = hiddenStates->strideAt(2);

  const LongType pleStride0 = pleWeight->strideAt(0);
  const LongType pleStride1 = pleWeight->strideAt(1);

  const LongType tokenStride0 = tokenIds->strideAt(0);
  const LongType tokenStride1 = tokenIds->strideAt(1);

  const LongType outStride0 = output->strideAt(0);
  const LongType outStride1 = output->strideAt(1);
  const LongType outStride2 = output->strideAt(2);

  const T scaleT = static_cast<T>(scale);

  auto func = PRAGMA_THREADS_FOR {
    for (auto pos = start; pos < stop; pos += increment) {
      const LongType b = pos / seqLen;
      const LongType s = pos % seqLen;

      const LongType rawTokenId = static_cast<LongType>(tokenBuf[b * tokenStride0 + s * tokenStride1]);
      const LongType hiddenBase = b * hiddenStride0 + s * hiddenStride1;
      const LongType outBase = b * outStride0 + s * outStride1;

      if (tokenRowInRange(rawTokenId, vocabSize)) {
        const LongType pleBase = rawTokenId * pleStride0;
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < hiddenDim; d++) {
          outBuf[outBase + d * outStride2] =
              hiddenBuf[hiddenBase + d * hiddenStride2] + pleBuf[pleBase + d * pleStride1] * scaleT;
        }
      } else {
        // ADR 0128: an out-of-range token id zero-fills the PLE term -- no read of pleBuf.
        PRAGMA_OMP_SIMD
        for (LongType d = 0; d < hiddenDim; d++) {
          outBuf[outBase + d * outStride2] = hiddenBuf[hiddenBase + d * hiddenStride2];
        }
      }
    }
  };

  samediff::Threads::parallel_for(func, 0, totalPositions);
}

void perLayerEmbedding(LaunchContext* context,
                        NDArray* hiddenStates,
                        NDArray* pleWeight,
                        NDArray* tokenIds,
                        NDArray* output,
                        double scale) {
  NDArray::preparePrimaryUse({output}, {hiddenStates, pleWeight, tokenIds});
  BUILD_DOUBLE_SELECTOR(hiddenStates->dataType(), tokenIds->dataType(), perLayerEmbedding_,
                        (hiddenStates, pleWeight, tokenIds, output, scale),
                        SD_FLOAT_TYPES, SD_INDEXING_TYPES);
  NDArray::registerPrimaryUse({output}, {hiddenStates, pleWeight, tokenIds});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
