/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_LEGACY_IDENTITY_KEYS_H
#define LIBND4J_KERNELSPEC_LEGACY_IDENTITY_KEYS_H

// A leaf header (std::string only) over the legacy-family half of the KernelSpec census identity
// enumeration (KernelLaneCoverage.cpp nativeCoverageIdentities / nativeCoverageLegacyKeyIndex). ADR-0167
// needs exactly two questions answered about a legacy op without including KernelLaneCoverage.h (which
// pulls graph/NativeDynamicShapePlan.h): "is this text a census legacy identity key?" (the rule parser in
// system/config/, fail-closed on an unknown key) and "which census key does this (LegacyOpTypeCode family,
// opNumber) slot carry?" (Level 2 graph-lane and Level 3 in-lane resolution). Both read the one index the
// census denominator and the execution ledger use, so a rule can never name a key the census does not
// enumerate. The key text itself is built by execution/OpIdentityKey.h legacyIdentityKey(), through
// kernelspec::nativeCoverageLegacyKey(); nothing here formats a key.

#include <string>

namespace sd {
namespace kernelspec {

// True iff `key` is exactly a "legacy/<FAMILY>/<opNumber>" identity the census enumerates in this build
// (selective-rendering aware: the legacy op lists are the very macro lists the native dispatch uses).
// Defined in impl/KernelLaneCoverage.cpp.
bool isNativeCoverageLegacyKey(const std::string& key);

// The census identity key of the legacy native entry point (LegacyOpTypeCode `legacyFamily`, native
// `legacyOpNum`), or "" when the pair names no enumerated legacy op (including legacyFamily <= 0 and
// legacyOpNum < 0, i.e. a slot that is not a legacy op). Defined in impl/KernelLaneCoverage.cpp.
std::string nativeCoverageLegacyKeyFor(int legacyFamily, int legacyOpNum);

// The op-timing label of the legacy native entry point (LegacyOpTypeCode `legacyFamily`, native `legacyOpNum`):
// "<FAMILY>_<opNumber>_<Functor>" (TRANSFORM_FLOAT_1_Sqrt). The family spelling and the functor name are the ones
// the census itself enumerates from loops/legacy_ops.h (the same identity as the key above), so no second table of
// legacy op names exists; the spelling is the one a legacy platform helper's op-timing row carries ahead of its
// "_ENGINE_<X>" suffix. Every LegacyXxxOp wrapper names its descriptor "LegacyOp", so this label (with
// graph::legacyOpIdentityHash(family, opNum) as the row's hash) is what tells one legacy op's timing row from
// another's. The string lives for the process; nullptr when the pair names no enumerated legacy op
// (legacyFamily == 0 and legacyOpNum < 0 included). Unlike nativeCoverageLegacyKeyFor it also answers the private
// *_INT family codes (negative LegacyOpTypeCode values). Defined in impl/KernelLaneCoverage.cpp.
const std::string* nativeCoverageLegacyLabelFor(int legacyFamily, int legacyOpNum);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LEGACY_IDENTITY_KEYS_H
