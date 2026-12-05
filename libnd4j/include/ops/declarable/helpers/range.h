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
// @author Yurii Shyrma (iuriish@yahoo.com), created on 27.08.2018
//

#ifndef LIBND4J_RANGE_H
#define LIBND4J_RANGE_H
#include <ops/declarable/helpers/helpers.h>
#include <ops/declarable/helpers/matmul.h>
#include <math/templatemath.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// Native's own length formula for the floating-point input/arg forms (the
// isR tensor-input branch and the tArgs branch of range's DECLARE_SHAPE_FN):
// TF's / numpy's arange length, ceil((limit - start) / delta), computed in
// double. Every lane that predicts or validates range's output length
// (DynamicShapePlanCompiler, every compiled graph backend's shape inference,
// ArithmeticSequenceContract) must call this -- never re-derive its own copy
// of the formula, and never reuse the old "(LongType)((limit-start)/delta)
// plus a start+steps*delta magnitude comparison" approximation, which
// silently floored instead of ceiling and disagreed with TF/numpy on
// boundary cases (e.g. start=10, limit=0, delta=-3 must produce 4 steps, not
// the 3 the old formula gave).
//
// ceil() of a negative quotient (limit-start and delta pointing in opposite
// directions, so the sequence never reaches limit) is always <= 0, so a
// caller's existing "length <= 0 is an error" check already declines a
// wrong-direction start/limit/delta with no extra sign test needed here.
SD_INLINE sd::LongType rangeLengthFloat(double start, double limit, double delta) {
  if (limit == start || delta == 0.0) return 0;
  const double raw = (limit - start) / delta;
  return sd::sd_cast<double, sd::LongType>(sd::math::sd_ceil<double, double>(raw));
}

// Native's own length formula for the integer input/arg forms (the isZ
// tensor-input branch and the iArgs branch of range's DECLARE_SHAPE_FN):
// exact integer ceil-division, computed without ever rounding through
// double. Unlike the float case, plain truncating integer division does NOT
// automatically make a wrong-direction start/limit/delta come out <= 0 (the
// sign of C++'s `%` follows the dividend, not the mathematical quotient), so
// this checks the direction explicitly before dividing.
SD_INLINE sd::LongType rangeLengthInteger(sd::LongType start, sd::LongType limit, sd::LongType delta) {
  const sd::LongType span = limit - start;
  if (span == 0 || delta == 0) return 0;
  if ((span > 0) != (delta > 0)) return 0;  // delta advances away from limit: empty, let the caller decline
  const sd::LongType quotient = span / delta;   // truncates toward zero; span and delta share a sign, so quotient >= 0
  const sd::LongType remainder = span % delta;  // zero, or the same sign as span (and delta)
  return remainder != 0 ? quotient + 1 : quotient;
}

// The one place every backend (CPU, CUDA, and any compiled lane admitted by
// ArithmeticSequenceContract) computes a range element's value, so they can
// never disagree. start + i*delta, with the multiply and the add each
// rounded to storage precision T on their own.
//
// For T == float or T == double, the multiply and the add are each native
// hardware operations a compiler could contract into one wider-precision
// fused multiply-add. nvcc is built --fmad=false and host code
// -ffp-contract=off, so neither contracts today; the explicit barrier keeps
// the separately rounded order stated in source and independent of the flags. This routes
// the multiply through matmul.h's matmulMultiply, the same contraction-
// blocking primitive ContractTemplates.h documents for MatmulProgram
// (volatile on CPU; an explicit fma-with-(-0.0) on CUDA), then adds
// separately -- never fma(i, delta, start) as one call.
//
// Every other storage type here is either an integer (CPU and CUDA already
// agree bit-for-bit: both convert the index to T and multiply/add in T, and
// integer arithmetic has no extended-precision contraction to disagree
// about) or a narrow float (HALF, BFLOAT16), whose operator*/operator+
// already round through the type's own working precision on every single
// operation -- the "round on its own" barrier the float/double branch above
// has to force by hand is already inherent to the type.
template <typename T>
SD_HOST_DEVICE SD_INLINE T rangeElementValue(sd::LongType i, T start, T delta) {
  if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value) {
    const T prod = matmulMultiply<T>(static_cast<T>(i), delta);
    return start + prod;
  } else {
    return start + static_cast<T>(i) * delta;
  }
}

// be careful: outVector must have c-order and ews = 1 !!!
SD_LIB_HIDDEN void range(LaunchContext* context, NDArray& start, NDArray& delta, NDArray& outVector);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_RANGE_H
