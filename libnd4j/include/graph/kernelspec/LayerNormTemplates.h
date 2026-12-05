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

#ifndef LIBND4J_KERNELSPEC_LAYERNORMTEMPLATES_H
#define LIBND4J_KERNELSPEC_LAYERNORMTEMPLATES_H

#include <graph/kernelspec/OnlineSoftmaxTemplates.h>
#include <math/templatemath.h>
#include <system/common.h>

#include <type_traits>

// ADR-0141: layer normalization's arithmetic, forward and backward, lives ONCE
// here as `template <typename Lane>` code over lane primitives. NormContract.cpp
// builds the LAYER_NORM / FUSED_LAYER_NORM and _BP NormPrograms from it through
// ExprGraphLane, which every graph lane emits through KernelTemplates.h's norm
// templates; the CPU helper (helpers/cpu/layer_norm.cpp) and the CUDA kernels
// (helpers/cuda/layer_norm.cu) instantiate it directly. None may restate a
// step. Row tiling, the reductions, loads/stores, the parameter decode and the
// loop order stay lane-local.
//
// One normalized slice x of n elements, gain g [and bias b], upstream gradient
// dy:
//   mean   = layerNormMean(Σ x, n)
//   v      = Σ layerNormSquaredDeviation(x, mean)        (a lane that folds the
//            product into its running sum as one rounding uses
//            layerNormVarianceStep)
// FUSED (helpers::layerNorm FUSED, fused_layer_norm):
//   invStd = layerNormInvStd(v, n, eps)
//   xhat   = layerNormNormalized(x, mean, invStd)
//   y      = layerNormScale(xhat, g)  |  layerNormScaleShift(xhat, g, b)
// STORED (layer_norm, every step a value of the storage type):
//   stdev  = layerNormStoredStdev(v, n, eps)
//   q      = layerNormStoredQuotient(x, mean, stdev)
//   y      = layerNormStoredScale(q, g)  |  layerNormStoredScaleShift(q, g, b)
// Backward, over the FUSED statistics:
//   dg    += layerNormGainGradientTerm(dy, xhat)          db += dy
//   a      = layerNormNormalizedGradient(dy, g)           dL/dxhat
//   meanA  = layerNormMean(Σ a, n)
//   meanAX = layerNormMean(Σ layerNormNormalizedGradientMoment(a, xhat), n)
//   dx     = layerNormInputGradient(a, xhat, meanA, meanAX, invStd)
// where the dg/db sums run over every slice and the dx sums over one.
// Backward, STORED (layer_norm_bp, over the STORED quotient q and stdev):
//   dg    += layerNormStoredGainGradientTerm(dy, q)       db += dy
//   a      = layerNormStoredNormalizedGradient(dy, g)
//   meanA  = layerNormStoredMean(Σ a, n)
//   meanAX = layerNormStoredMean(Σ layerNormStoredNormalizedGradientMoment(a, q), n)
//   dx     = layerNormStoredInputGradient(a, q, meanA, meanAX, stdev)
//
// Required Lane primitives (duck-typed, no base class):
//   Value constant(double) const;
//   Value add/subtract/multiply/divide(Value, Value) const;
//   Value squareRoot(Value) const;                     // IEEE sqrt
//   Value multiplyAdd(Value a, Value b, Value c) const; // a * b + c; a lane may
//                                                       // round it once (fma)
// and, for the STORED forms only,
//   Value storageRound(Value) const;  // the value stored to the storage type
//                                     // and read back
//   Value roundedMultiplyAdd(Value a, Value b, Value c) const;
//                                     // storageRound(a * b) + c, one rounding
//                                     // (multiplyAdd) when the storage type is
//                                     // the accumulator

namespace sd {
namespace kernelspec {

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormMean(const Lane& lane, typename Lane::Value sum,
                                                  typename Lane::Value count) {
  return lane.divide(sum, count);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormDeviation(const Lane& lane, typename Lane::Value x,
                                                       typename Lane::Value mean) {
  return lane.subtract(x, mean);
}

// One element's term of the centered variance sum (two-pass: the deviations
// are squared after the mean is known, since the one-pass E[x^2] - E[x]^2
// cancels every significant bit when |mean| dominates the spread).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormSquaredDeviation(const Lane& lane, typename Lane::Value x,
                                                              typename Lane::Value mean) {
  const auto deviation = layerNormDeviation(lane, x, mean);
  return lane.multiply(deviation, deviation);
}

// The variance sum's running step acc + (x - mean)^2, for a lane that folds the
// term into its sum through multiplyAdd.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormVarianceStep(const Lane& lane, typename Lane::Value accumulator,
                                                          typename Lane::Value x, typename Lane::Value mean) {
  const auto deviation = layerNormDeviation(lane, x, mean);
  return lane.multiplyAdd(deviation, deviation, accumulator);
}

// 1 / sqrt(v / n + eps): sqrt rounds before the reciprocal.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormInvStd(const Lane& lane, typename Lane::Value varianceSum,
                                                    typename Lane::Value count, typename Lane::Value epsilon) {
  const auto root = lane.squareRoot(lane.add(lane.divide(varianceSum, count), epsilon));
  return lane.divide(lane.constant(1.0), root);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormNormalized(const Lane& lane, typename Lane::Value x,
                                                        typename Lane::Value mean, typename Lane::Value invStd) {
  return lane.multiply(layerNormDeviation(lane, x, mean), invStd);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormScale(const Lane& lane, typename Lane::Value normalized,
                                                   typename Lane::Value gain) {
  return lane.multiply(normalized, gain);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormScaleShift(const Lane& lane, typename Lane::Value normalized,
                                                        typename Lane::Value gain, typename Lane::Value bias) {
  return lane.multiplyAdd(normalized, gain, bias);
}

// STORED: stdev = sqrt(variance + eps) from an already-stored variance, with
// epsilon, their sum and the root each a storage value -- layer_norm_bp's
// varianceAlongDimension result, then applyScalar(Add, eps) and Sqrt.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredStdevOfVariance(const Lane& lane, typename Lane::Value variance,
                                                                   typename Lane::Value epsilon) {
  return lane.storageRound(lane.squareRoot(lane.storageRound(lane.add(variance, lane.storageRound(epsilon)))));
}

// STORED: stdev = sqrt(v / n + eps) with the variance, epsilon, their sum and
// the root each a storage value.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredStdev(const Lane& lane, typename Lane::Value varianceSum,
                                                         typename Lane::Value count, typename Lane::Value epsilon) {
  const auto variance = lane.storageRound(lane.divide(varianceSum, count));
  return layerNormStoredStdevOfVariance(lane, variance, epsilon);
}

// STORED: (x - mean) / stdev with the mean, the centered value and the quotient
// each a storage value.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredQuotient(const Lane& lane, typename Lane::Value x,
                                                            typename Lane::Value mean, typename Lane::Value stdev) {
  const auto centered = lane.storageRound(layerNormDeviation(lane, x, lane.storageRound(mean)));
  return lane.storageRound(lane.divide(centered, stdev));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredScale(const Lane& lane, typename Lane::Value quotient,
                                                         typename Lane::Value gain) {
  return lane.storageRound(lane.multiply(quotient, gain));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredScaleShift(const Lane& lane, typename Lane::Value quotient,
                                                              typename Lane::Value gain, typename Lane::Value bias) {
  return lane.storageRound(lane.roundedMultiplyAdd(quotient, gain, bias));
}

// dL/dgain's term of one element; dL/dbias's is gradOut itself.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormGainGradientTerm(const Lane& lane, typename Lane::Value gradOut,
                                                              typename Lane::Value normalized) {
  return lane.multiply(gradOut, normalized);
}

// a = dL/dxhat = gradOut * gain.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormNormalizedGradient(const Lane& lane, typename Lane::Value gradOut,
                                                                typename Lane::Value gain) {
  return lane.multiply(gradOut, gain);
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormNormalizedGradientMoment(const Lane& lane,
                                                                      typename Lane::Value normalizedGradient,
                                                                      typename Lane::Value normalized) {
  return lane.multiply(normalizedGradient, normalized);
}

// dx = invStd * (a - mean(a) - xhat * mean(a * xhat)).
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormInputGradient(const Lane& lane, typename Lane::Value normalizedGradient,
                                                           typename Lane::Value normalized,
                                                           typename Lane::Value meanGradient,
                                                           typename Lane::Value meanGradientMoment,
                                                           typename Lane::Value invStd) {
  return lane.multiply(invStd, lane.subtract(lane.subtract(normalizedGradient, meanGradient),
                                             lane.multiply(normalized, meanGradientMoment)));
}

// STORED: a mean stored as the storage type.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredMean(const Lane& lane, typename Lane::Value sum,
                                                        typename Lane::Value count) {
  return lane.storageRound(layerNormMean(lane, sum, count));
}

// STORED: one element's dL/dgain term, quotient * gradOut as a storage value.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredGainGradientTerm(const Lane& lane, typename Lane::Value gradOut,
                                                                    typename Lane::Value quotient) {
  return lane.storageRound(lane.multiply(quotient, gradOut));
}

// STORED: a = gradOut * gain as a storage value.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredNormalizedGradient(const Lane& lane, typename Lane::Value gradOut,
                                                                      typename Lane::Value gain) {
  return lane.storageRound(layerNormNormalizedGradient(lane, gradOut, gain));
}

template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredNormalizedGradientMoment(const Lane& lane,
                                                                            typename Lane::Value normalizedGradient,
                                                                            typename Lane::Value quotient) {
  return lane.storageRound(layerNormNormalizedGradientMoment(lane, normalizedGradient, quotient));
}

// STORED: dx = ((a - mean(a)) - q * mean(a * q)) / stdev, the centered
// gradient, the moment term, their difference and the quotient each a storage
// value.
template <typename Lane>
SD_HOST_DEVICE typename Lane::Value layerNormStoredInputGradient(const Lane& lane,
                                                                 typename Lane::Value normalizedGradient,
                                                                 typename Lane::Value quotient,
                                                                 typename Lane::Value meanGradient,
                                                                 typename Lane::Value meanGradientMoment,
                                                                 typename Lane::Value stdev) {
  const auto centered = lane.storageRound(lane.subtract(normalizedGradient, meanGradient));
  const auto moment = lane.storageRound(lane.multiply(quotient, meanGradientMoment));
  return lane.storageRound(lane.divide(lane.storageRound(lane.subtract(centered, moment)), stdev));
}

// a * b + c as two roundings: the scalar lanes' multiplyAdd unless the kernel
// pins one rounding (CUDA passes fma).
struct LayerNormProductSum {
  template <typename AccT>
  SD_HOST_DEVICE AccT operator()(AccT a, AccT b, AccT c) const {
    return a * b + c;
  }
};

// Scalar host/device lane: the native CPU helper and CUDA kernels instantiate
// the templates above through it, with AccT the kernel's accumulator, StorageT
// the type a STORED step rounds to and MultiplyAdd the kernel's a * b + c.
template <typename AccT, typename StorageT = AccT, typename MultiplyAdd = LayerNormProductSum>
struct ScalarLayerNormLane : ScalarSoftmaxLane<AccT> {
  MultiplyAdd productSum;
  SD_HOST_DEVICE AccT squareRoot(AccT x) const { return sd::math::sd_sqrt<AccT, AccT>(x); }
  SD_HOST_DEVICE AccT multiplyAdd(AccT a, AccT b, AccT c) const { return productSum(a, b, c); }
  SD_HOST_DEVICE AccT storageRound(AccT x) const { return static_cast<AccT>(static_cast<StorageT>(x)); }
  SD_HOST_DEVICE AccT roundedMultiplyAdd(AccT a, AccT b, AccT c) const {
    if constexpr (std::is_same<StorageT, AccT>::value) {
      return multiplyAdd(a, b, c);
    } else {
      return storageRound(a * b) + c;
    }
  }
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LAYERNORMTEMPLATES_H
