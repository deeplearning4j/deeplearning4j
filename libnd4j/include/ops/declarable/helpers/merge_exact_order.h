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
// Exact cross-type order for the merge selecting folds: mergemaxindex, and mergemax_bp's routing pass.
//
// mergemaxindex picks, per element, the input holding the largest value; mergemax_bp routes the gradient to that
// input. When the inputs have different storage types, no single storage holds every value exactly. An INT64 or
// UINT64 beside a floating input has no exact common type at all (ADR-0203 section 3), and comparing in a rounded type
// merges distinct values and moves the winner (INT64 2^53 + 1 and DOUBLE 2^53 tie in DOUBLE). A selecting op
// therefore never takes a lossy conversion (ADR-0203 (a)); the fold compares each pair exactly instead:
//   - every floating storage (FP8, HALF, BFLOAT16, FLOAT32, DOUBLE), BOOL and every integer of 32 bits or fewer is
//     held exactly as a DOUBLE;
//   - INT64 and UINT64 are held in their own type;
//   - a DOUBLE meets a 64-bit integer through its integral part (exact for every finite double inside the integer's
//     range) and its fractional remainder; an INT64 meets a UINT64 through its sign.
// The winner rule is sd_mergeMaxWins's (ADR-0182, math/templatemath.h): a NaN winner is never displaced, a NaN
// candidate displaces a non-NaN winner, otherwise a candidate must be strictly greater, so ties keep the earlier
// input. For inputs of one type it is exactly sd_mergeMaxWins<T>.
// The element read is one switch over the storage dtype (the helpers/IntegerScalar.h pattern), so the CPU loop and the
// CUDA kernel share it. Include only from the merge helper translation units.

#ifndef LIBND4J_HELPERS_MERGE_EXACT_ORDER_H
#define LIBND4J_HELPERS_MERGE_EXACT_ORDER_H

#include <array/DataType.h>
#include <math/templatemath.h>
#include <system/common.h>
#include <types/bfloat16.h>
#include <types/float16.h>
#include <types/float8.h>

#include <cstdint>

namespace sd {
namespace ops {
namespace helpers {

/** One element of any merge input, held without rounding (see the header). */
struct MergeExactKey {
  static constexpr int kReal = 0;        // the value is in `real`: floating, BOOL, or an integer of 32 bits or fewer
  static constexpr int kSigned64 = 1;    // the value is in `i64`
  static constexpr int kUnsigned64 = 2;  // the value is in `u64`
  int kind;
  double real;
  LongType i64;
  UnsignedLong u64;
};

/** Whether `type` is a storage mergeExactKeyAt reads. */
SD_HOST_DEVICE SD_INLINE bool isMergeExactType(DataType type) {
  switch (type) {
    case DataType::BOOL:
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
    case DataType::HALF:
    case DataType::BFLOAT16:
    case DataType::FLOAT32:
    case DataType::DOUBLE:
    case DataType::INT8:
    case DataType::UINT8:
    case DataType::INT16:
    case DataType::UINT16:
    case DataType::INT32:
    case DataType::UINT32:
    case DataType::INT64:
    case DataType::UINT64:
      return true;
    default:
      return false;
  }
}

SD_HOST_DEVICE SD_INLINE MergeExactKey mergeExactReal(double value) {
  MergeExactKey key;
  key.kind = MergeExactKey::kReal;
  key.real = value;
  key.i64 = 0;
  key.u64 = 0;
  return key;
}

/** Element `offset` of `buffer` (storage `type`, isMergeExactType), held exactly. Every DOUBLE conversion below is
 *  exact: the small floating formats widen through FLOAT32, which holds each of their values. */
SD_HOST_DEVICE SD_INLINE MergeExactKey mergeExactKeyAt(const void* buffer, LongType offset, DataType type) {
  switch (type) {
    case DataType::BOOL:
      return mergeExactReal(static_cast<const bool*>(buffer)[offset] ? 1.0 : 0.0);
    case DataType::FLOAT8:
      return mergeExactReal(static_cast<double>(static_cast<float>(static_cast<const float8*>(buffer)[offset])));
    case DataType::FLOAT8_E5M2:
      return mergeExactReal(static_cast<double>(static_cast<float>(static_cast<const float8_e5m2*>(buffer)[offset])));
    case DataType::HALF:
      return mergeExactReal(static_cast<double>(static_cast<float>(static_cast<const float16*>(buffer)[offset])));
    case DataType::BFLOAT16:
      return mergeExactReal(static_cast<double>(static_cast<float>(static_cast<const bfloat16*>(buffer)[offset])));
    case DataType::FLOAT32:
      return mergeExactReal(static_cast<double>(static_cast<const float*>(buffer)[offset]));
    case DataType::DOUBLE:
      return mergeExactReal(static_cast<const double*>(buffer)[offset]);
    case DataType::INT8:
      return mergeExactReal(static_cast<double>(static_cast<const int8_t*>(buffer)[offset]));
    case DataType::UINT8:
      return mergeExactReal(static_cast<double>(static_cast<const uint8_t*>(buffer)[offset]));
    case DataType::INT16:
      return mergeExactReal(static_cast<double>(static_cast<const int16_t*>(buffer)[offset]));
    case DataType::UINT16:
      return mergeExactReal(static_cast<double>(static_cast<const uint16_t*>(buffer)[offset]));
    case DataType::INT32:
      return mergeExactReal(static_cast<double>(static_cast<const int32_t*>(buffer)[offset]));
    case DataType::UINT32:
      return mergeExactReal(static_cast<double>(static_cast<const uint32_t*>(buffer)[offset]));
    case DataType::INT64: {
      MergeExactKey key = mergeExactReal(0.0);
      key.kind = MergeExactKey::kSigned64;
      key.i64 = static_cast<LongType>(static_cast<const int64_t*>(buffer)[offset]);
      return key;
    }
    case DataType::UINT64: {
      MergeExactKey key = mergeExactReal(0.0);
      key.kind = MergeExactKey::kUnsigned64;
      key.u64 = static_cast<UnsignedLong>(static_cast<const uint64_t*>(buffer)[offset]);
      return key;
    }
    default:
      // Unreachable: every caller admits the storage with isMergeExactType before reading.
      return mergeExactReal(0.0);
  }
}

/** Three-way order of a non-NaN double `d` against `i`: negative, zero or positive as d is below, equal to or above i.
 *  2^63 and -2^63 are exact doubles, and every double in [-2^63, 2^63) truncates to an in-range INT64 whose own double
 *  value is exact (it is d's integral part). With t = trunc(d), |d - t| < 1, so t != i decides the order and t == i
 *  leaves only the fractional remainder. */
SD_HOST_DEVICE SD_INLINE int mergeExactCompareRealSigned(double d, LongType i) {
  if (d >= 9223372036854775808.0) return 1;
  if (d < -9223372036854775808.0) return -1;
  const LongType t = static_cast<LongType>(d);
  if (t != i) return t < i ? -1 : 1;
  const double integral = static_cast<double>(t);
  return d > integral ? 1 : (d < integral ? -1 : 0);
}

/** mergeExactCompareRealSigned for a UINT64: every negative double is below it, 2^64 and above are above it. */
SD_HOST_DEVICE SD_INLINE int mergeExactCompareRealUnsigned(double d, UnsignedLong u) {
  if (d < 0.0) return -1;
  if (d >= 18446744073709551616.0) return 1;
  const UnsignedLong t = static_cast<UnsignedLong>(d);
  if (t != u) return t < u ? -1 : 1;
  return d > static_cast<double>(t) ? 1 : 0;
}

/** Three-way order of an INT64 against a UINT64. */
SD_HOST_DEVICE SD_INLINE int mergeExactCompareSignedUnsigned(LongType i, UnsignedLong u) {
  if (i < 0) return -1;
  const UnsignedLong v = static_cast<UnsignedLong>(i);
  return v < u ? -1 : (v > u ? 1 : 0);
}

/** Three-way order of two keys, neither a NaN: negative, zero or positive as a is below, equal to or above b.
 *  -0 and +0 are equal. */
SD_HOST_DEVICE SD_INLINE int mergeExactCompare(const MergeExactKey& a, const MergeExactKey& b) {
  if (a.kind == MergeExactKey::kReal) {
    if (b.kind == MergeExactKey::kReal) return a.real < b.real ? -1 : (b.real < a.real ? 1 : 0);
    return b.kind == MergeExactKey::kSigned64 ? mergeExactCompareRealSigned(a.real, b.i64)
                                              : mergeExactCompareRealUnsigned(a.real, b.u64);
  }
  if (b.kind == MergeExactKey::kReal) {
    return a.kind == MergeExactKey::kSigned64 ? -mergeExactCompareRealSigned(b.real, a.i64)
                                              : -mergeExactCompareRealUnsigned(b.real, a.u64);
  }
  if (a.kind == MergeExactKey::kSigned64) {
    if (b.kind == MergeExactKey::kSigned64) return a.i64 < b.i64 ? -1 : (b.i64 < a.i64 ? 1 : 0);
    return mergeExactCompareSignedUnsigned(a.i64, b.u64);
  }
  if (b.kind == MergeExactKey::kUnsigned64) return a.u64 < b.u64 ? -1 : (b.u64 < a.u64 ? 1 : 0);
  return -mergeExactCompareSignedUnsigned(b.i64, a.u64);
}

SD_HOST_DEVICE SD_INLINE bool mergeExactIsNan(const MergeExactKey& key) {
  return key.kind == MergeExactKey::kReal && sd::math::sd_isnan<double>(key.real);
}

/** sd_mergeMaxWins(candidate, winner) on exact keys: a NaN winner is never displaced, a NaN candidate displaces a
 *  non-NaN winner, otherwise the candidate must be strictly greater, so ties keep the earlier input. */
SD_HOST_DEVICE SD_INLINE bool mergeExactWins(const MergeExactKey& candidate, const MergeExactKey& winner) {
  if (mergeExactIsNan(winner)) return false;
  if (mergeExactIsNan(candidate)) return true;
  return mergeExactCompare(candidate, winner) > 0;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_MERGE_EXACT_ORDER_H
