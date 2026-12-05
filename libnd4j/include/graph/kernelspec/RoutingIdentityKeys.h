/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_ROUTING_IDENTITY_KEYS_H
#define LIBND4J_KERNELSPEC_ROUTING_IDENTITY_KEYS_H

// ADR-0167: the keys a per-op routing rule may be written under, and the order
// one op answers to them. All three routing levels (eager helper selection,
// DSP graph-lane selection, in-lane route selection) build their lookup from
// routingIdentityKeys() and validate a rule's key through
// routingKeyRejection(), so a rule means the same op at every level and a rule
// that could match nothing at its level is refused when it is set.
//
// A leaf header (std::string / std::vector only), like LegacyIdentityKeys.h:
// the eager dispatch translation unit and system/config/ include it without
// pulling KernelLaneCoverage.h or the DSP plan headers. Defined in
// impl/KernelLaneCoverage.cpp.

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The keys an op answers to, most specific first:
//   1. "legacy/<FAMILY>/<opNumber>" when (legacyFamily, legacyOpNum) is a
//      census legacy identity (one native legacy entry point);
//   2. "declarable/<name>" when `declarableOpName` is not empty (the op's own
//      registered primary name);
//   3. `rowName` when not empty (the KernelSpec row the op lowers to, shared
//      by every declarable op and legacy entry point that lowers to it).
// The first key a rule is written under decides; a caller resolves them in
// this order and stops at the first match.
std::vector<std::string> routingIdentityKeys(int legacyFamily, int legacyOpNum, const std::string& declarableOpName,
                                             const std::string& rowName);

// The name of the KernelSpec row an op lowers to: the row of the legacy
// identity when (legacyFamily, legacyOpNum) names one, else the row registered
// for `declarableDescriptorHash` (0 = no declarable op). "" when the op has no
// row, or while the row catalog is not registered yet. This never registers
// the catalog itself (it is called from eager dispatch); a rule written under
// a row name registers it when the rule is set (routingKeyRejection), so a row
// rule is never missed for that reason.
std::string routingRowNameFor(int legacyFamily, int legacyOpNum, long long declarableDescriptorHash);

// "" when a rule at this level may be written under `key`; otherwise the
// reason it may not, naming what would be accepted. A key is accepted when it
// is
//   - a census legacy identity ("legacy/<FAMILY>/<opNumber>");
//   - "declarable/<name>" where <name> is a registered declarable op;
//   - the name of a registered KernelSpec row.
// `eagerHelperLevel`: the eager level honors a legacy rule in the helper hook
// NativeOpExecutioner calls for that family
// (ops::platforms::eagerLegacyHelperHookExists, LegacyHelperRouting.h). A
// legacy identity of a family without that hook on this artifact is refused
// at this level, and so is a row such an identity lowers to (the rule would
// hold for the row's declarable ops and be ignored for that entry point).
// `canonicalKey` (optional) receives the spelling the rule must be stored
// under so that routingIdentityKeys() finds it: the primary name of a
// declarable op given by an alias, the row's own name for a row alias, `key`
// itself otherwise. Naming a row registers the row catalog (once).
std::string routingKeyRejection(const std::string& key, bool eagerHelperLevel, std::string* canonicalKey = nullptr);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROUTING_IDENTITY_KEYS_H
