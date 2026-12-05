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
//  @author raver119@gmail.com
//
#include <execution/Threads.h>
#include <math/MaterializedArithmetic.h>
#include <ops/declarable/helpers/helpers.h>
#include <system/type_boilerplate.h>

#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

SD_LIB_HIDDEN void crossBatched(LaunchContext *context, NDArray *a, NDArray *b, NDArray *o);

// The type cross accumulates in over the storage type T; the CPU path below and cuda/cross.cu's
// crossCuda both take it from here. An integer storage multiplies and subtracts in T's own wrapping
// arithmetic (sd_wrapping_mul / sd_wrapping_sub: two's complement modulo 2^bits, never a signed
// overflow, and no rounding boundary to state). Every float storage
// (FLOAT32/DOUBLE/HALF/BFLOAT16) multiplies and subtracts in DOUBLE and rounds to T once, at the
// store: the compute type the central "cross" KernelSpec row states (KernelSpecOpTable.cpp,
// KernelComputeType::DOUBLE), whichever dtypes the build compiles.
template <typename T>
using CrossAccT = typename std::conditional<std::is_integral<T>::value, T, double>::type;

// firstA * firstB - secondA * secondB in CrossAccT<T>: one component c_k = a_{k+1}*b_{k+2} -
// a_{k+2}*b_{k+1} of the cross product. For a float storage the two products are independent, so
// math::sd_add_materialized (math/MaterializedArithmetic.h) is the explicit, non-contracting rounding
// boundary of their sum -- the boundary GELU/mish/silu_bp's own functors (ops/ops.h) use at their
// two-product sums and the central "cross" row states via materializedSum. A fused multiply-add
// would leave open which of the two products the add absorbs, so the products round separately
// and are never fused; every artifact now builds with contraction off (nvcc --fmad=false), and
// this states that order explicitly.
template <typename T>
SD_HOST_DEVICE SD_INLINE CrossAccT<T> crossComponent(T firstA, T firstB, T secondA, T secondB) {
  using AccT = CrossAccT<T>;
  if constexpr (std::is_integral<T>::value) {
    return static_cast<AccT>(
        math::sd_wrapping_sub(math::sd_wrapping_mul(firstA, firstB), math::sd_wrapping_mul(secondA, secondB)));
  } else {
    return math::sd_add_materialized(static_cast<AccT>(firstA) * static_cast<AccT>(firstB),
                                     -(static_cast<AccT>(secondA) * static_cast<AccT>(secondB)));
  }
}

// The cross product of the length-3 vectors a and b into o, each read and written through its own
// layout; every component is rounded into o's storage once, at the store.
template <typename T>
void SD_INLINE crossVector(NDArray *a, NDArray *b, NDArray *o) {
  const T a0 = a->e<T>(0);
  const T a1 = a->e<T>(1);
  const T a2 = a->e<T>(2);

  const T b0 = b->e<T>(0);
  const T b1 = b->e<T>(1);
  const T b2 = b->e<T>(2);

  o->p(LongType(0L), crossComponent<T>(a1, b2, a2, b1));
  o->p(1L, crossComponent<T>(a2, b0, a0, b2));
  o->p(2L, crossComponent<T>(a0, b1, a1, b0));
}

void SD_INLINE cross(LaunchContext *context, NDArray *a, NDArray *b, NDArray *o) {
  BUILD_SINGLE_SELECTOR(a->dataType(), crossVector, (a, b, o), SD_NUMERIC_TYPES);
}


void weightedCrossEntropyWithLogitsFunctor(LaunchContext *context, NDArray *targets, NDArray *input,
                                           NDArray *weights, NDArray *output);
}  // namespace helpers
}  // namespace ops
}  // namespace sd
