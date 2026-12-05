/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_FUSED_MEMBERS_H
#define LIBND4J_KERNELSPEC_FUSED_MEMBERS_H

#include <graph/kernelspec/KernelSpec.h>

namespace sd {
namespace kernelspec {

// A slot-dependent MAP body, composed from the registered FusedBindingProfiles.
// Keep this object alive through planning/admission/emission: the MAP invocation
// points into spec. Nothing is registered in a backend-local op catalog.
struct FusedElementwiseChainProgram {
  KernelSpec spec;
  std::vector<double> scalars;
  std::string reason;
  bool supported() const { return reason.empty(); }
};

bool isFusedElementwiseChainRow(const KernelSpec* row);
bool hasKernelExprMapProgram(const KernelSpec* row);

// An explicit-domain gradient MAP: a REDUCTION-category row whose body runs
// over input indexSpaceInput's full shape (maximum_bp/biasadd_bp with one
// output spec per gradient, reduce_sum_bp/reduce_mean_bp/reduce_norm1_bp with
// a single implicit output). Defined in KernelSpec.cpp; this is the single
// predicate for "REDUCTION body over an index space" -- every lane admits
// this row shape through it, never by re-deriving hasBody/indexSpaceInput
// or matching on an op name.
bool isGradientMap(const KernelSpec& spec);

// An explicit-domain MAP: a body over input indexSpaceInput's shape, read at
// the position itself (reduce_sum_bp, add_bp, maximum_bp, biasadd_bp, ...). A
// lane that holds one position per invocation runs its positions program, and
// a fold of its own for each output that sums over the axes its likeInput
// broadcasts along (MapTemplates.h's kernelExprMapFolds).
bool isIndexSpaceMap(const KernelSpec* row);

// The declarable ABI: iArgs are member codes; inputs after input 0 supply one
// secondary per consuming member, in order; tArgs[0:2] hold clip bounds. The
// binding profile supplies every operand of each member's existing ExprGraph.
// No equations or backend emission decisions belong in this binding layer.
// DSP also calls this with per-member constant secondaries (the same optional
// boolean/value ABI as the native helper). Such members consume no tensor input;
// their value is storage-rounded by the generated scalar binding.
FusedElementwiseChainProgram describeFusedElementwiseChain(
    const KernelSpec* row, const LongType* codes, int numCodes,
    const double* tArgs, int numTArgs, int tensorInputs, DataType storage,
    const bool* secondaryIsConstant = nullptr, const double* secondaryConstants = nullptr);

// The registration-time proof that `extra`, declared an extraTarget of the FUSED code whose primary target is
// `target` (KernelSpecRegistry::registerFusedBinding / bindFusedExtraTarget), states the same equation: "" when it
// does, else the first difference. The two bodies are compared node for node -- op, payload, index, compute scope and
// every tag -- after each operand read is put in one form: the operand position it reads (the row's inputs, then its
// scalars, the order a FusedBindingProfile binds) and whether it reads it as a T value. A wired input is a T; a
// compare word compares as the bound it pairs with (a chain's bounds arrive rounded to T); STORAGE_ROUND of a T
// operand or of a SCALAR_PARAM is that operand as a T; a bare SCALAR_PARAM is unrounded. So a scalar op's threshold
// input and a declarable's storage-rounded threshold tArg are one operand, and nothing else is forgiven. A difference
// fails the bind, which throws at catalog init.
std::string fusedExtraTargetBodyMismatch(const KernelSpec& target, const KernelSpec& extra);

}  // namespace kernelspec
}  // namespace sd
#endif
