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

#ifndef LIBND4J_LEGACYOPTYPECODES_H
#define LIBND4J_LEGACYOPTYPECODES_H

#include <array/DataType.h>

namespace sd {
namespace graph {

// Wire-protocol numeric codes for NativeSlot.legacy.legacyOpType.
// These MUST match the values the Java-side DSP compiler writes. See
// NativeDynamicShapePlan.cpp's legacy-op switch for the one-to-one mapping
// to the LegacyXxxOp C++ classes.
//
// Categorization notes relevant to backend routing:
//   - LEGACY_NOT_SET (0): slot is not a legacy op wrapper.
//   - LEGACY_TRANSFORM_SAME..LEGACY_SCALAR_BOOL (1..7),
//     LEGACY_PAIRWISE_BOOL (18), and LEGACY_TRANSFORM_ANY (19):
//     element-wise ops; Triton-compilable.
//   - LEGACY_REDUCE_FLOAT..LEGACY_REDUCE3 (8..12), LEGACY_INDEX_REDUCE (14),
//     LEGACY_BROADCAST (15): read reduction/broadcast dims from block.getAxis();
//     wrap NativeOpExecutioner C-APIs with no Triton IR emitter — must route
//     to SLOT_BY_SLOT.
//   - LEGACY_STATS (13), LEGACY_BROADCAST_BOOL (16): read dims from iArgs
//     directly; currently treated as capturable.
//   - LEGACY_RANDOM (17): RNG ops.
enum LegacyOpTypeCode : int {
  LEGACY_NOT_SET              = 0,
  LEGACY_TRANSFORM_SAME       = 1,
  LEGACY_TRANSFORM_STRICT     = 2,
  LEGACY_TRANSFORM_FLOAT      = 3,
  LEGACY_TRANSFORM_BOOL       = 4,
  LEGACY_SCALAR               = 5,
  LEGACY_PAIRWISE_TRANSFORM   = 6,
  LEGACY_SCALAR_BOOL          = 7,
  LEGACY_REDUCE_FLOAT         = 8,
  LEGACY_REDUCE_SAME          = 9,
  LEGACY_REDUCE_BOOL          = 10,
  LEGACY_REDUCE_LONG          = 11,
  LEGACY_REDUCE3              = 12,
  LEGACY_STATS                = 13,
  LEGACY_INDEX_REDUCE         = 14,
  LEGACY_BROADCAST            = 15,
  LEGACY_BROADCAST_BOOL       = 16,
  LEGACY_RANDOM               = 17,
  LEGACY_PAIRWISE_BOOL        = 18,
  LEGACY_TRANSFORM_ANY        = 19,
  // Private Vulkan eager-execution identities. The Java DSP wire protocol
  // does not allocate separate integer family codes, but native Vulkan
  // legacy entry points preserve these families explicitly. Negative values
  // keep them outside the stable Java wire range while reusing NativeSlot's
  // family lookup path.
  LEGACY_BROADCAST_INT        = -1,
  LEGACY_PAIRWISE_INT         = -2,
  LEGACY_SCALAR_INT           = -3,
};

// True for legacy op types whose reduction/broadcast dimensions live in
// block.getAxis() rather than block.getIArguments(). The DSP Java compiler
// packs dims into iArgs, so these types need axis mirrored from iArgs before
// validateAndExecute is called.
inline constexpr bool legacyOpReadsAxisFromIArgs(int code) noexcept {
  return (code >= LEGACY_REDUCE_FLOAT && code <= LEGACY_REDUCE3) ||
         code == LEGACY_INDEX_REDUCE ||
         code == LEGACY_BROADCAST;
}

// True for legacy op types that wrap NativeOpExecutioner C-APIs which have no
// Triton IR emitter. These must route to SLOT_BY_SLOT at segment-build time so
// they execute via the native kernel path rather than failing GPU compile.
inline constexpr bool legacyOpRequiresSlotBySlot(int code) noexcept {
  return legacyOpReadsAxisFromIArgs(code);
}

// Descriptor identity for a plan-owned legacy wrapper. Every LegacyXxxOp shares
// the "LegacyOp" descriptor, so the family code and op number are its semantic
// identity. Plan builders stamp this onto the wrapper's descriptor; slot opHash,
// segment cache keys, and backend catalogs then tell legacy ops apart.
inline constexpr long long legacyOpIdentityHash(int code, int opNum) noexcept {
  unsigned long long hash = 0xcbf29ce484222325ULL;
  hash = (hash ^ static_cast<unsigned int>(code)) * 0x100000001b3ULL;
  hash = (hash ^ static_cast<unsigned int>(opNum)) * 0x100000001b3ULL;
  return static_cast<long long>(hash);
}

// The legacy ops whose extraParams are a condition's compare / eps / mode group
// (ops.h conditionHolds): CompareAndSet (scalar 33, pairwise 12),
// CompareAndReplace (pairwise 13), CompareAndSetTransform
// (transform_same 13), MatchConditionBool (transform_bool 5) and MatchCondition
// (scalar_bool / pairwise_bool / broadcast_bool 5, reduce_long 2), plus
// FirstIndex / LastIndex (index_reduce 4 / 5), which test MatchConditionBool.
// Numbers are loops/legacy_ops.h's.
inline constexpr bool legacyOpTakesConditionParams(int code, int opNum) noexcept {
  switch (code) {
    case LEGACY_SCALAR: return opNum == 33;
    case LEGACY_PAIRWISE_TRANSFORM: return opNum == 12 || opNum == 13;
    case LEGACY_TRANSFORM_SAME: return opNum == 13;
    case LEGACY_TRANSFORM_BOOL: return opNum == 5;
    case LEGACY_SCALAR_BOOL:
    case LEGACY_PAIRWISE_BOOL:
    case LEGACY_BROADCAST_BOOL: return opNum == 5;
    case LEGACY_REDUCE_LONG: return opNum == 2;
    case LEGACY_INDEX_REDUCE: return opNum == 4 || opNum == 5;
    default: return false;
  }
}

// The type a legacy op's extraParams buffer holds for parameter storage
// `storage` (the type the family types its params pointer by). BOOL holds no
// condition -- static_cast<bool> read mode 3 back as 1 and compare 0.5 as true,
// and the eager route (Java's long conversion) disagreed with the declarable one
// on 0.5 -- so a condition op over BOOL storage carries its group as FLOAT32 and
// decides the condition there (ops.h conditionParam / conditionHoldsAt,
// ADR-0174). Every other op and storage keeps its parameters in the storage
// type. The one rule the declarable wrappers, Java's condition ops and the
// KernelSpec scalar binding all read.
inline constexpr DataType legacyParamStorage(int code, int opNum, DataType storage) noexcept {
  return storage == DataType::BOOL && legacyOpTakesConditionParams(code, opNum) ? DataType::FLOAT32 : storage;
}

// How many extraParams a legacy functor reads unconditionally: CompareAndSet /
// CompareAndReplace / CompareAndSetTransform read params[0..3] (compare, set, eps,
// mode) with no null arm, so a wrapper handed fewer must fail closed rather than
// pass a null or short buffer. 0 for every functor that reads none or tolerates
// null (MatchCondition / MatchConditionBool test their extraParams first).
inline constexpr int legacyRequiredParamCount(int code, int opNum) noexcept {
  return (code == LEGACY_SCALAR && opNum == 33) ||
                 (code == LEGACY_PAIRWISE_TRANSFORM && (opNum == 12 || opNum == 13)) ||
                 (code == LEGACY_TRANSFORM_SAME && opNum == 13)
             ? 4
             : 0;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_LEGACYOPTYPECODES_H
