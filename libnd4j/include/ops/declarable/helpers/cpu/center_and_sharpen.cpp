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

//
// center_and_sharpen / center_and_sharpen_bp — CPU implementation.
//
// Forward, per row b of the [batch, dim] input: the softmax op's row (kernelspec/RowSoftmaxTemplates.h) over the
// logits centerAndSharpenLogit(input[b, d], center[d], temperature) (helpers/center_and_sharpen.h), the math the CUDA
// helper instantiates too.
// Backward: dLdInput[b, d] = centerAndSharpenInputGradient(p[b, d], gradOut[b, d], dot_b, temperature), with p the
// forward recomputed and dot_b = sum_d gradOut[b, d] * p[b, d]; dLdCenter[d] = -sum_b dLdInput[b, d].
// Everything is done in AggregateType<T> (FLOAT for HALF/BFLOAT16); the arrays are read and written through their own
// strides.
//

#include <execution/Threads.h>
#include <ops/declarable/helpers/center_and_sharpen.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {

namespace {

// Row b's softmax max and floored sum.
template <typename T>
void centerAndSharpenRowStats(const CenterAndSharpenRows<T>& rows, const typename CenterAndSharpenRows<T>::Lane& lane,
                              LongType b, typename CenterAndSharpenRows<T>::AccT& rowMax,
                              typename CenterAndSharpenRows<T>::AccT& flooredSum) {
  using AccT = typename CenterAndSharpenRows<T>::AccT;
  AccT folded = lane.negativeInfinity();
  for (LongType d = 0; d < rows.dim; d++)
    folded = kernelspec::rowSoftmaxMaxCombine(lane, folded, kernelspec::rowSoftmaxMaxCandidate(lane, rows.logit(lane, b, d)));
  rowMax = kernelspec::rowSoftmaxMax(lane, folded);
  AccT sum = static_cast<AccT>(0);
  for (LongType d = 0; d < rows.dim; d++) sum += kernelspec::rowSoftmaxExponential(lane, rows.logit(lane, b, d), rowMax);
  flooredSum = kernelspec::rowSoftmaxSumFloor(lane, sum);
}

template <typename T>
void centerAndSharpen_(NDArray* input, NDArray* center, NDArray* output, double temperature) {
  using Rows = CenterAndSharpenRows<T>;
  using AccT = typename Rows::AccT;
  const Rows rows(input->buffer(), input->shapeInfo(), center->buffer(), center->shapeInfo(), temperature);
  T* z = output->bufferAsT<T>();
  const LongType zRow = shape::stride(output->shapeInfo())[0];
  const LongType zCol = shape::stride(output->shapeInfo())[1];

  auto func = PRAGMA_THREADS_FOR {
    const typename Rows::Lane lane{};
    for (auto b = start; b < stop; b++) {
      AccT rowMax, sum;
      centerAndSharpenRowStats(rows, lane, b, rowMax, sum);
      // Each logit is read before its own output is written, so the output may alias the input.
      for (LongType d = 0; d < rows.dim; d++)
        z[b * zRow + d * zCol] = static_cast<T>(rows.probability(lane, b, d, rowMax, sum));
    }
  };
  samediff::Threads::parallel_tad(func, 0, rows.batch);
}

template <typename T>
void centerAndSharpenBp_(NDArray* input, NDArray* center, NDArray* gradOutput, NDArray* dLdInput, NDArray* dLdCenter,
                         double temperature) {
  using Rows = CenterAndSharpenRows<T>;
  using AccT = typename Rows::AccT;
  const Rows rows(input->buffer(), input->shapeInfo(), center->buffer(), center->shapeInfo(), temperature);
  const T* g = gradOutput->bufferAsT<T>();
  const LongType gRow = shape::stride(gradOutput->shapeInfo())[0];
  const LongType gCol = shape::stride(gradOutput->shapeInfo())[1];
  T* dx = dLdInput->bufferAsT<T>();
  const LongType dxRow = shape::stride(dLdInput->shapeInfo())[0];
  const LongType dxCol = shape::stride(dLdInput->shapeInfo())[1];
  T* dc = dLdCenter->bufferAsT<T>();
  const LongType dcCol = centerAndSharpenVectorStride(dLdCenter->shapeInfo());

  // Per row, in AccT: the softmax max, the floored sum and dot(gradOut, p).
  std::vector<AccT> rowMax(static_cast<size_t>(rows.batch)), rowSum(static_cast<size_t>(rows.batch)),
      rowDot(static_cast<size_t>(rows.batch));

  auto inputGrad = PRAGMA_THREADS_FOR {
    const typename Rows::Lane lane{};
    for (auto b = start; b < stop; b++) {
      centerAndSharpenRowStats(rows, lane, b, rowMax[b], rowSum[b]);
      AccT dot = static_cast<AccT>(0);
      for (LongType d = 0; d < rows.dim; d++)
        dot += static_cast<AccT>(g[b * gRow + d * gCol]) * rows.probability(lane, b, d, rowMax[b], rowSum[b]);
      rowDot[b] = dot;
      for (LongType d = 0; d < rows.dim; d++)
        dx[b * dxRow + d * dxCol] = static_cast<T>(
            centerAndSharpenInputGradient(lane, rows.probability(lane, b, d, rowMax[b], rowSum[b]),
                                          static_cast<AccT>(g[b * gRow + d * gCol]), dot, rows.temperature));
    }
  };
  samediff::Threads::parallel_tad(inputGrad, 0, rows.batch);

  // dLdCenter[d] = -sum_b dLdInput[b, d], summed in AccT from the recomputed gradients, not the rounded dLdInput.
  auto centerGrad = PRAGMA_THREADS_FOR {
    const typename Rows::Lane lane{};
    for (auto d = start; d < stop; d++) {
      AccT acc = static_cast<AccT>(0);
      for (LongType b = 0; b < rows.batch; b++)
        acc -= centerAndSharpenInputGradient(lane, rows.probability(lane, b, d, rowMax[b], rowSum[b]),
                                             static_cast<AccT>(g[b * gRow + d * gCol]), rowDot[b], rows.temperature);
      dc[d * dcCol] = static_cast<T>(acc);
    }
  };
  samediff::Threads::parallel_for(centerGrad, 0, rows.dim);
}

}  // namespace

void centerAndSharpen(NDArray* input, NDArray* center, NDArray* output, double temperature, LaunchContext* context) {
  NDArray::preparePrimaryUse({output}, {input, center});
  BUILD_SINGLE_SELECTOR(input->dataType(), centerAndSharpen_, (input, center, output, temperature), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({output}, {input, center});
}

void centerAndSharpenBp(NDArray* input, NDArray* center, NDArray* gradOutput, NDArray* dLdInput, NDArray* dLdCenter,
                        double temperature, LaunchContext* context) {
  NDArray::preparePrimaryUse({dLdInput, dLdCenter}, {input, center, gradOutput});
  BUILD_SINGLE_SELECTOR(input->dataType(), centerAndSharpenBp_,
                        (input, center, gradOutput, dLdInput, dLdCenter, temperature), SD_FLOAT_TYPES);
  NDArray::registerPrimaryUse({dLdInput, dLdCenter}, {input, center, gradOutput});
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd
