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

#ifndef LIBND4J_DATATYPE_JOIN_H
#define LIBND4J_DATATYPE_JOIN_H

#include <array/DataType.h>

// The ADR-0166 type-promotion join -- DataTypeUtils::resultType's decision procedure -- as a
// dependency-free constexpr core, so the identical logic is usable both at runtime
// (DataTypeUtils::resultType, array/impl/DataTypeUtils.cpp, delegates to resultTypeJoin below)
// and at compile time (sd::math::promote_type, types/type_promote.h, delegates to the same
// function). This is the ONE implementation of the lattice; nothing else may re-derive it.
//
// Why this cannot just live on DataTypeUtils: type_promote.h cannot #include
// <array/DataTypeUtils.h> (or <types/types.h>, which also reaches it). DataTypeUtils.h includes
// <types/float16.h> and <types/bfloat16.h> directly, and those two headers each #include
// <types/type_promote.h> themselves, at global scope, for their own mixed-operand operators
// (see type_promote.h's own top-of-file comment). If type_promote.h included DataTypeUtils.h,
// the cycle would re-enter float16.h/bfloat16.h's include guard while still mid-expansion --
// struct float16/bfloat16 would be incomplete at the point DataTypeUtils.h needs them complete.
// array/DataType.h has no #includes of its own (verified: it is the bare enum), so it -- and
// this header, which only adds the enum's join -- is the one layer both sides can safely share.
//
// exponentBits/mantissaBits/storageBits/isFloatKind/isUnsignedIntKind restate, rather than call,
// DataTypeUtils::exponentBits/mantissaBits/storageBits/isFloatType/isUnsignedIntType
// (array/DataTypeUtils.h, all five already constexpr and already unguarded -- pure facts about
// the DataType enum, independent of selective-rendering HAS_* gates) for the same cyclic-include
// reason. They are restated verbatim, not redesigned: if DataTypeUtils.h's own dependency on
// float16.h/bfloat16.h is ever removed, these five should delegate to DataTypeUtils instead of
// restating it. isIntegerKind and everything below are net new: ADR-0166's join previously had
// no compile-time-usable form at all, only a plain (non-constexpr) runtime function hidden in
// array/impl/DataTypeUtils.cpp's anonymous namespace.
namespace sd {
namespace dtypejoin {

// ---- Per-dtype facts (restated from DataTypeUtils.h; see header comment above) ----

constexpr int exponentBits(DataType dataType) {
  switch (dataType) {
    case FLOAT8: return 4;
    case FLOAT8_E5M2: return 5;
    case HALF: return 5;
    case BFLOAT16: return 8;
    case FLOAT32: return 8;
    case DOUBLE: return 11;
    default: return 0;
  }
}

constexpr int mantissaBits(DataType dataType) {
  switch (dataType) {
    case FLOAT8: return 3;
    case FLOAT8_E5M2: return 2;
    case HALF: return 10;
    case BFLOAT16: return 7;
    case FLOAT32: return 23;
    case DOUBLE: return 52;
    default: return 0;
  }
}

constexpr int storageBits(DataType dataType) {
  switch (dataType) {
    case BOOL:
    case FLOAT8:
    case FLOAT8_E5M2:
    case INT8:
    case UINT8: return 8;
    case HALF:
    case BFLOAT16:
    case INT16:
    case UINT16: return 16;
    case FLOAT32:
    case INT32:
    case UINT32: return 32;
    case DOUBLE:
    case INT64:
    case UINT64: return 64;
    default: return 0;
  }
}

constexpr bool isFloatKind(DataType dataType) {
  switch (dataType) {
    case FLOAT8:
    case FLOAT8_E5M2:
    case HALF:
    case BFLOAT16:
    case FLOAT32:
    case DOUBLE: return true;
    default: return false;
  }
}

constexpr bool isUnsignedIntKind(DataType dataType) {
  switch (dataType) {
    case UINT8:
    case UINT16:
    case UINT32:
    case UINT64: return true;
    default: return false;
  }
}

// New: the precise "one of the 8 integer DataTypes" check, unguarded by HAS_*. The join only
// ever receives a DataType produced from a C++ type that is actually compiled in this build
// (type_promote.h's type_to_datatype<T> is itself HAS_*-guarded, exactly like type_rank<T>), so
// no selective-rendering guard is needed here -- a DataType this function is ever asked about,
// in either the runtime or the compile-time caller, is already known to be real. Mirrors
// DataTypeUtils::isIntegerType's enumerator set, minus the HAS_* guards that answer a different
// question there ("does this build render kernels for it") than the one this join asks ("what
// kind is this DataType").
constexpr bool isIntegerKind(DataType dataType) {
  switch (dataType) {
    case INT8:
    case INT16:
    case INT32:
    case INT64:
    case UINT8:
    case UINT16:
    case UINT32:
    case UINT64: return true;
    default: return false;
  }
}

// bool(0) < integer(1) < float(2); -1 outside the join's arithmetic domain (ADR-0166).
constexpr int kindRank(DataType type) {
  return type == BOOL ? 0 : (isIntegerKind(type) ? 1 : (isFloatKind(type) ? 2 : -1));
}

// The narrowest float DataType whose (exponent, mantissa) dominates both operands' -- ADR-0166's
// float-v-float rule: HALF(5,10) v BFLOAT16(8,7) -> FLOAT32(8,23), the narrowest type in
// ascending storage order whose exponent *and* mantissa both meet or exceed the need. HAS_*-
// guarded exactly like the original array/impl/DataTypeUtils.cpp anonymous-namespace version:
// the walk may only land on a type this build actually compiles, so a selective build that
// excludes a candidate never receives it as an answer.
constexpr DataType narrowestFloatCovering(DataType a, DataType b) {
  const DataType kFloatsByWidth[] = {
#ifdef HAS_FLOAT8
      FLOAT8, FLOAT8_E5M2,
#endif
#ifdef HAS_FLOAT16
      HALF,
#endif
#ifdef HAS_BFLOAT16
      BFLOAT16,
#endif
#ifdef HAS_FLOAT32
      FLOAT32,
#endif
#ifdef HAS_DOUBLE
      DOUBLE,
#endif
  };
  const int needExponent = exponentBits(a) > exponentBits(b) ? exponentBits(a) : exponentBits(b);
  const int needMantissa = mantissaBits(a) > mantissaBits(b) ? mantissaBits(a) : mantissaBits(b);
  for (DataType candidate : kFloatsByWidth) {
    if (exponentBits(candidate) >= needExponent && mantissaBits(candidate) >= needMantissa) return candidate;
  }
  return DOUBLE;  // unreachable while DOUBLE (11,52) is compiled: it dominates every other float.
}

// Smallest signed integer DataType whose storage is strictly wider (in bits) than
// `unsignedBits`; UNKNOWN when no compiled signed type is wide enough (ADR-0166's integer-v-
// integer, mixed-signedness rule). HAS_*-guarded exactly like the original.
constexpr DataType smallestSignedWiderThanBits(int unsignedBits) {
  const DataType kSignedByWidth[] = {
#ifdef HAS_INT8
      INT8,
#endif
#ifdef HAS_INT16
      INT16,
#endif
#ifdef HAS_INT32
      INT32,
#endif
#ifdef HAS_LONG
      INT64,
#endif
  };
  for (DataType candidate : kSignedByWidth) {
    if (storageBits(candidate) > unsignedBits) return candidate;
  }
  return UNKNOWN;
}

// The ADR-0166 join itself. Byte-for-byte the same decision procedure as
// DataTypeUtils::resultType (array/impl/DataTypeUtils.cpp) computed before this header existed;
// DataTypeUtils::resultType now delegates here instead of keeping its own copy. Manifestly
// symmetric: every branch below resolves by an *intrinsic* property of the two operands (which
// kind outranks the other; the pairwise max of exponent/mantissa; which operand is the unsigned
// one; which signed candidate is wide enough) rather than by which one was passed as `typeX`, so
// resultTypeJoin(a, b) == resultTypeJoin(b, a) for every pair -- see TypePromotionJoinConsistency
// Test (runtime) and type_promote.h's own static_asserts (compile time) for the proof.
constexpr DataType resultTypeJoin(DataType typeX, DataType typeY) {
  if (typeX == typeY) return typeX;

  const int kindX = kindRank(typeX);
  const int kindY = kindRank(typeY);
  // Outside the arithmetic join's domain: preserve resultType's historical silent fallback
  // (return the first operand) instead of inventing behavior for a type the join was never
  // asked to cover.
  if (kindX < 0 || kindY < 0) return typeX;

  // Different kind: the higher-kind operand wins, unchanged (BOOL v integer, BOOL v float, or
  // integer v float) -- the existing, intentional framework rule, not something ADR-0166 alters.
  if (kindX != kindY) return kindX > kindY ? typeX : typeY;

  if (kindX == 2) return narrowestFloatCovering(typeX, typeY);

  // Both integer. Same signedness: wider wins. Mixed signedness: the smallest signed type with
  // MORE value bits than the unsigned operand, widened again if that would still narrow the
  // given signed operand; DOUBLE when no signed type is wide enough (UINT64 v any signed type).
  const bool xUnsigned = isUnsignedIntKind(typeX);
  const bool yUnsigned = isUnsignedIntKind(typeY);
  if (xUnsigned == yUnsigned) return storageBits(typeX) >= storageBits(typeY) ? typeX : typeY;

  const DataType unsignedType = xUnsigned ? typeX : typeY;
  const DataType signedType = xUnsigned ? typeY : typeX;
  const DataType widerSigned = smallestSignedWiderThanBits(storageBits(unsignedType));
  if (widerSigned == UNKNOWN) return DOUBLE;
  return storageBits(widerSigned) >= storageBits(signedType) ? widerSigned : signedType;
}

}  // namespace dtypejoin
}  // namespace sd

#endif  // LIBND4J_DATATYPE_JOIN_H
