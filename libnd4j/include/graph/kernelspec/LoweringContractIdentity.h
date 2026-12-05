/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The lowering-content fingerprint of an admitted range (ArtifactIdentity.h key "loweringContract"): what a
// precompiled artifact must have been lowered FROM, beyond its members' row names and the shape key. A record that
// names only rows lets an artifact baked by an older lowering of the same rows be imported after the lowering
// changed; a hand-bumped cache ABI was the only guard, and the next lowering change forgets it (ADR-0200 Decision 6
// invariant 6, ADR-0201).
//
// Computed from each member's RowDispatch exactly as admission holds it, never by emitting:
//  - the program kind and the row's name;
//  - the program's expression graphs node for node (the MAP body, the argument body, the last-axis-halves body, the
//    matmul epilogue, the rotation and position-bias programs, the reduction triple);
//  - the dispatch's compute and storage types;
//  - every per-call program its family's describer derived and holds on the RowDispatch (a GEMM's alpha/beta
//    epilogue, reduce/norm/loss passes, a fused chain's invocation spec, a dense recurrence's gate graphs, ...), and
//    for a staged dispatch each part's whole lowering contract plus the combines and loops wiring them -- one walk,
//    appendFamilyDerivedGraphs in the implementation, with a case per RowProgramKind and a compile-time guard on
//    the kind count, so a new family cannot skip it;
//  - the central region dispatchProgramMetadata states: semantic, decline reason, operand/result positions, every
//    resolved attribute (LAYOUT's copy_order and expansion, an epilogue's parameters, per-operand order and storage)
//    and the contract signatures (accumulator, rounding, association) -- except each operand's extents and strides,
//    which enter an identity only through the shape key and the baked-extent record (graph/CanonicalBindingLayout.h).
// A lowering change that changes any of these changes the fingerprint, so an artifact lowered before it misses.
//
// Isolated header: included by the artifact-identity runtime half (graph/dispatch/impl/ArtifactIdentitySlot.cpp), its
// own implementation, and RowDispatch.cpp (which defines programAttributeIsOperandExtent beside the tail it names).

#ifndef LIBND4J_KERNELSPEC_LOWERING_CONTRACT_IDENTITY_H
#define LIBND4J_KERNELSPEC_LOWERING_CONTRACT_IDENTITY_H

#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The fingerprint's format; a change to what the walk below appends changes it.
inline constexpr const char* kLoweringContractFormat = "lowering-contract-v2";

// True for a dispatchProgramMetadata attribute that states one operand's extents or strides (the common tail's
// input_shape_<i>, input_strides_<i>, output_shape_<i>, output_strides_<i>). Defined in RowDispatch.cpp, from the
// same stem list the tail writes.
SD_LIB_HIDDEN bool programAttributeIsOperandExtent(const std::string& name);

// SHA-256, as 64 lower-case hex digits, of the members' lowering contracts in slot order.
SD_LIB_HIDDEN std::string loweringContractFingerprint(const std::vector<RowDispatch>& members);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_LOWERING_CONTRACT_IDENTITY_H
