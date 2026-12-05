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

#ifndef LIBND4J_HELPERS_CENTER_AND_SHARPEN_H
#define LIBND4J_HELPERS_CENTER_AND_SHARPEN_H

#include <system/op_boilerplate.h>
#include <array/NDArray.h>
#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <graph/kernelspec/RowSoftmaxTemplates.h>
#include <helpers/shape.h>
#include <ops/op_types.h>

namespace sd {
namespace ops {
namespace helpers {

// ADR-0141: output[b, :] = softmax(centerAndSharpenLogit(input[b, :], center, temperature)), the softmax
// kernelspec/RowSoftmaxTemplates.h's row. The CPU and CUDA helpers instantiate these through
// kernelspec::ScalarRowSoftmaxLane<AggregateType<T>>; neither restates them.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value centerAndSharpenLogit(const Lane& lane, typename Lane::Value x,
                                                          typename Lane::Value center,
                                                          typename Lane::Value temperature) {
  return lane.divide(lane.subtract(x, center), temperature);
}

// dL/dinput[b, d] from the probability, its gradient and the row's dot(gradOut, probability);
// dL/dcenter[d] is minus its sum over the batch.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value centerAndSharpenInputGradient(const Lane& lane, typename Lane::Value probability,
                                                                  typename Lane::Value gradOut,
                                                                  typename Lane::Value rowDot,
                                                                  typename Lane::Value temperature) {
  return lane.divide(kernelspec::softmaxGradient(lane, probability, gradOut, rowDot), temperature);
}

// The element stride of the length-dim center (or its gradient): any rank with one non-unit dimension.
SD_INLINE LongType centerAndSharpenVectorStride(const LongType* shapeInfo) {
  LongType nonUnit = -1;
  shape::isCommonVector(shapeInfo, nonUnit);
  return nonUnit < 0 ? 0 : shape::stride(shapeInfo)[nonUnit];
}

// The [batch, dim] input and the length-dim center of one call, typed and read through their own strides, and the
// logits and probabilities of its rows in AccT = AggregateType<T>. Built on the host from the buffers the lane reads
// (primary on CPU, special on CUDA) and the host shape infos; how a lane folds a row's max and sum stays lane-local.
template <typename T>
struct CenterAndSharpenRows {
  using AccT = typename simdOps::AggregateType<T>::type;
  using Lane = kernelspec::ScalarRowSoftmaxLane<AccT>;

  const T* x;
  LongType xRow, xCol;
  const T* c;
  LongType cCol;
  AccT temperature;
  LongType batch, dim;

  CenterAndSharpenRows(const void* input, const LongType* inputShapeInfo, const void* center,
                       const LongType* centerShapeInfo, double t)
      : x(reinterpret_cast<const T*>(input)),
        xRow(shape::stride(inputShapeInfo)[0]),
        xCol(shape::stride(inputShapeInfo)[1]),
        c(reinterpret_cast<const T*>(center)),
        cCol(centerAndSharpenVectorStride(centerShapeInfo)),
        temperature(static_cast<AccT>(t)),
        batch(shape::sizeAt(inputShapeInfo, 0)),
        dim(shape::sizeAt(inputShapeInfo, 1)) {}

  SD_HOST_DEVICE AccT logit(const Lane& lane, LongType b, LongType d) const {
    return centerAndSharpenLogit(lane, static_cast<AccT>(x[b * xRow + d * xCol]), static_cast<AccT>(c[d * cCol]),
                                 temperature);
  }

  SD_HOST_DEVICE AccT probability(const Lane& lane, LongType b, LongType d, AccT rowMax, AccT flooredSum) const {
    return kernelspec::rowSoftmaxProbability(lane, kernelspec::rowSoftmaxExponential(lane, logit(lane, b, d), rowMax),
                                             flooredSum);
  }
};

SD_LIB_HIDDEN void centerAndSharpen(NDArray* input, NDArray* center, NDArray* output,
                                     double temperature, LaunchContext* context);

SD_LIB_HIDDEN void centerAndSharpenBp(NDArray* input, NDArray* center, NDArray* gradOutput,
                                       NDArray* dLdInput, NDArray* dLdCenter,
                                       double temperature, LaunchContext* context);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
