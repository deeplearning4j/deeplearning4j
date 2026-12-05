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
// Exact floor(a * n / d) over 64-bit unsigned operands, through the 128-bit product: a proportional index (a bin, a
// bucket, a scaled position) without a 64-bit overflow or a floating rounding. Host code forms the product from four
// 32 x 32 partial products, so it needs neither __int128 (which MSVC lacks) nor a compiler intrinsic; device code uses
// __umul64hi.
//
#ifndef LIBND4J_MATH_EXACT_SCALED_QUOTIENT_H
#define LIBND4J_MATH_EXACT_SCALED_QUOTIENT_H

#include <system/common.h>

#include <cstdint>

namespace sd {
namespace math {

// The exact product of two 64-bit unsigned words, as its high and low words.
struct WideProduct {
  uint64_t hi;
  uint64_t lo;
};

SD_HOST_DEVICE SD_INLINE WideProduct wideProduct(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
  return {static_cast<uint64_t>(__umul64hi(static_cast<unsigned long long>(a), static_cast<unsigned long long>(b))),
          a * b};
#else
  const uint64_t aLow = a & 0xFFFFFFFFULL;
  const uint64_t aHigh = a >> 32;
  const uint64_t bLow = b & 0xFFFFFFFFULL;
  const uint64_t bHigh = b >> 32;
  const uint64_t lowLow = aLow * bLow;
  const uint64_t lowHigh = aLow * bHigh;
  const uint64_t highLow = aHigh * bLow;
  const uint64_t highHigh = aHigh * bHigh;
  // Every partial product is below 2^64, and the middle column's three 32-bit terms sum below 2^34.
  const uint64_t middle = (lowLow >> 32) + (lowHigh & 0xFFFFFFFFULL) + (highLow & 0xFFFFFFFFULL);
  return {highHigh + (lowHigh >> 32) + (highLow >> 32) + (middle >> 32), (middle << 32) | (lowLow & 0xFFFFFFFFULL)};
#endif
}

// floor(a * n / d), exact, for d > a. Then a * n / d < n, so the quotient fits 64 bits and the product's high word is
// below d, which is what the 128 / 64 long division below needs: its remainder stays below d, and a shift that carries
// out of 64 bits means the true value exceeds d, so subtracting d (modulo 2^64) gives the true remainder. A product
// that fits 64 bits takes the single division.
SD_HOST_DEVICE SD_INLINE uint64_t scaledQuotientFloor(uint64_t a, uint64_t n, uint64_t d) {
  const WideProduct product = wideProduct(a, n);
  if (product.hi == 0) return product.lo / d;
  uint64_t remainder = product.hi;
  uint64_t quotient = 0;
  for (int bit = 63; bit >= 0; --bit) {
    const bool carry = (remainder >> 63) != 0;
    remainder = (remainder << 1) | ((product.lo >> bit) & 1ULL);
    quotient <<= 1;
    if (carry || remainder >= d) {
      remainder -= d;
      quotient |= 1ULL;
    }
  }
  return quotient;
}

}  // namespace math
}  // namespace sd

#endif  // LIBND4J_MATH_EXACT_SCALED_QUOTIENT_H
