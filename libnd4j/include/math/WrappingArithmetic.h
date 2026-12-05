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
// The one rule for integer accumulation that wraps: libnd4j's integer sums and products (GEMM, segment sums and
// products, and every other integer fold) are specified to wrap modulo the accumulator's width 2^w at every step, as
// two's complement does. Accumulating in a SIGNED integer type makes each overflowing step undefined behaviour in
// C++ (the tree builds without -fwrapv), so a compiler may assume it never happens. The unsigned twin wraps modulo
// the same 2^w by definition and holds the same bits, so a fold run in WrappingArithmeticOf<AccT> computes exactly
// the specified result. Converting a signed storage value to the twin is defined (modulo 2^w); the result converts
// back to its storage type once, at the store.
//
// The accumulator type itself (which width a storage type folds in) is not this header's decision: it stays
// simdOps::AggregateType<T> (ops/op_types.h, ADR-0166) or whatever product accumulator the caller states. This
// header only says what arithmetic that accumulator runs in.
//
#ifndef LIBND4J_MATH_WRAPPING_ARITHMETIC_H
#define LIBND4J_MATH_WRAPPING_ARITHMETIC_H

#include <system/common.h>

#include <type_traits>

namespace sd {

// The arithmetic an accumulator of type T runs in: the unsigned twin of a signed integral T, T itself otherwise
// (floating types, unsigned integers, and bool, which is not signed and has no unsigned twin).
template <typename T, bool = std::is_integral<T>::value && std::is_signed<T>::value>
struct WrappingArithmetic {
  using type = T;
};

template <typename T>
struct WrappingArithmetic<T, true> {
  using type = typename std::make_unsigned<T>::type;
};

// The twin must not promote to int: integer arithmetic on a type narrower than int runs in (signed) int, where a
// product such as 65535 * 65535 overflows. Feed the accumulator type, simdOps::AggregateType<T>::type (at least 32
// bits for every integer type), never raw 8- or 16-bit storage.
template <typename T>
struct WrappingArithmeticChecked {
  static_assert(!(std::is_integral<T>::value && !std::is_same<T, bool>::value && sizeof(T) < sizeof(int)),
                "WrappingArithmeticOf<T>: the twin must not promote to int -- an integer narrower than int computes in "
                "signed int and can overflow; pass simdOps::AggregateType<T>::type instead");
  using type = typename WrappingArithmetic<T>::type;
};

template <typename T>
using WrappingArithmeticOf = typename WrappingArithmeticChecked<T>::type;

// A floating scalar (a GEMM's alpha or beta, a scale) in WrappingArithmeticOf<T>: converted to T first, exactly as a
// fold in T would read it, then to the twin, so a negative value lands on its two's-complement residue. A negative
// double converted straight to an unsigned type is undefined.
template <typename T>
SD_HOST_DEVICE SD_INLINE WrappingArithmeticOf<T> wrappingScalar(double value) {
  return static_cast<WrappingArithmeticOf<T>>(static_cast<T>(value));
}

}  // namespace sd

#endif  // LIBND4J_MATH_WRAPPING_ARITHMETIC_H
