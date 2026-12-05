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

#ifndef LIBND4J_KERNELSPEC_NATIVETYPEPOLICY_H
#define LIBND4J_KERNELSPEC_NATIVETYPEPOLICY_H

#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecConsistency.h>
#include <ops/declarable/OpDescriptor.h>

#include <cstdint>
#include <string>
#include <vector>

// Single dtype-source derivation (user-approved 2026-11-07,
// .kompile/memory/dtype_single_source_design.md; supersedes the earlier
// catalog-dtype-derivation.md split this file originally
// shipped): a row's admitted dtype mask is ALWAYS
// kernelCoverageNativeDtypeMask(row) -- the op's own DECLARE_TYPES, read
// through its live descriptor -- for a CANONICAL row whose op resolves.
// KernelSpec::dtypes is never an admission source for such a row any more;
// every external reader (coverage ledger, sample generation, lane/admission
// checks) MUST go through effectiveKernelSpecDtypes() below, never
// row->dtypes directly. For a CANONICAL row, row's own `dtypes` field keeps
// exactly one narrower, legitimate job unrelated to admission: the "v1
// StableHLO consumer mask" self-consistency KernelSpec::validate() checks
// against a body's own bodyDescribes signatures (see KernelSpec.h's
// `dtypes` doc comment) -- this derivation does not touch that invariant.
// A LEGACY row is different: its family-keyed native mask
// (SD_COVERAGE_LEGACY(...), KernelLaneCoverage.cpp) is one shared type list
// per family code, not a per-opNum source, so effectiveKernelSpecDtypes()
// unions it with row->dtypes rather than overriding -- a LEGACY row's own
// `dtypes` field can still be the thing keeping a specific opNum's admission
// narrower than its family's shared list. See effectiveKernelSpecDtypes()'s
// own doc comment below for the full per-identity-kind rule.
//
// kernelCoverageDtypeCell below is the single dtype-cell derivation every
// coverage/admission probe reads instead of three previously-independent
// "position 0 is the cell" rules.

namespace sd {
namespace kernelspec {

// The one operand every coverage/admission probe sweeps the harness's dtype
// across for `row` (KernelLaneCoverage.cpp) -- the single derivation that
// replaces three previously-independent "position 0 is the cell" rules
// (nativeCoverageIdentities, kernelCoverageProbeInputTypes,
// kernelCoverageNativeDtypeMask). isOutput == false: the cell is input
// operand `index`; every OTHER input position is resolved from the row's
// own native descriptor/signatures, never forced to the swept dtype.
// isOutput == true: the cell is output `index` (always 0 today); every
// input position resolves independently and the swept dtype binds the
// output instead.
//
// Derived only from fields the row already carries (no per-op table).
// First match wins:
//   1. row->sampleDTypeArgumentCount > 0 -> output 0. A DArg binds the
//      swept dtype (sequence_mask's output-dtype argument), not input 0.
//   2. row->sourceCoordKind == INDIRECT -> the IndexMovement's own
//      value-carrying operand (kernelspec/IndexMovement.h): updatesOperand
//      for SCATTER (scatter_nd's updates operand, not its indices operand),
//      else dataOperand when >= 0 (the GATHER family's data operand).
//      Falls through to the next rule when the relevant operand is < 0.
//   3. An explicitly set row->layoutDataInput. The field's own default is 0
//      with no separate "unset" flag (KernelSpec.h), so "explicitly set" is
//      read as "!= 0" -- the only values any row sets it to today (fill:
//      1, triu_bp: 1, reverse_bp: -1; KernelSpecOpTable.cpp). A row that
//      never calls .layoutDataInput() keeps the implicit 0, which already
//      equals this function's own rule-5 fallback for position 0 on a row
//      with no literalIntInput pins, so no row's cell changes by treating
//      an explicit 0 the same as unset. -1 names the LAST input
//      (reverse_bp's backward convention).
//   4. row->numInputs <= 0 -> output 0 (rank/size/shape_of/eye/range/...).
//   5. Otherwise, the first input position NOT pinned by a literalIntInput
//      whose own dtype is fixed independent of the sweep (atProbeDType ==
//      false): e.g. scatter_nd's pinned indices operand (0) is skipped.
//      Every input pinned -> output 0.
struct KernelDtypeCell {
  bool isOutput = false;
  int index = 0;
};

KernelDtypeCell kernelCoverageDtypeCell(const KernelSpec* row);

// ADR-0151 section 3: the ONE cell-key resolution both the native census
// (nativeCoverageIdentities, KernelLaneCoverage.cpp) and the execution
// ledger (opCoverageProbeDtype, DeclarableOp.cpp) call, so a dtype-mask cell
// and a recorded execution can never be keyed by two different operand
// conventions for the same op. `row` present -> kernelCoverageDtypeCell(row)
// above (the row's own declared contract) is authoritative. `row` absent
// (no KernelSpec row registered yet for this op) falls back to the
// pre-row convention derived from the op's REAL descriptor: zero declared
// inputs -> output 0 (a generator), else input 0 -- never a hardcoded
// "always input 0" rule that ignores a genuinely zero-input op.
KernelDtypeCell resolveCoverageDtypeCell(sd::ops::OpDescriptor* descriptor, const KernelSpec* row);

// THE single source of truth for "what dtypes does this row admit" --
// every external consumer (coverage ledger, sample generation, lane
// admission, dispatch) must call this instead of reading row->dtypes
// directly.
//
// CANONICAL row: always kernelCoverageNativeDtypeMask(row) -- the op's own
// live DECLARE_TYPES -- regardless of whatever row->dtypes holds (ADR-0203
// section 8). A row-level .dtypes()/withDtypes() call never narrows or widens
// admission: for a row with signatures it is the body-described union
// KernelSpec::validate checks, for a signature-less row the declared
// sweep/sample set. An op excluded from this build admits nothing.
//
// LEGACY row: kernelCoverageNativeDtypeMask(row) derives from the
// SD_COVERAGE_LEGACY(...) family table (KernelLaneCoverage.cpp), one shared
// type list per family code, not a per-opNum source -- some member opNums
// legitimately need a wider storage set than their family's compute/dispatch
// list states (e.g. LEGACY_RANDOM's several convert-on-store distributions
// vs. its SD_FLOAT_TYPES draw-type family entry). Result is the UNION of
// that family mask and row->dtypes, never a pure override: a row-level
// .dtypes() call can still widen admission here, and must stay in place
// wherever it is the only thing keeping admission as narrow as the family
// list already allows.
//
// NATIVE_FUSED row (no descriptor, no legacy family/opNum tuple): keeps
// row->dtypes unconditionally -- there is no native source to derive from.
uint32_t effectiveKernelSpecDtypes(const KernelSpec* row);

// The dtypes `spec`'s body-described signatures admit: the union KernelSpec::validate already checks a row's dtype
// mask against. A uniform signature counts its shared input/output types; a predicate, mixed-input, index or count
// signature counts its input types. A signature with bodyDescribes = false (native accepts, no lane body proven)
// admits nothing here. The reference harness reads it to tell a RowGraph's legitimate OUT_OF_DOMAIN cell (a dtype the
// row does not admit) from a domain rule that contradicts the row's own admission.
uint32_t kernelSpecBodyDescribedDtypes(const KernelSpec& spec);

// kernelCoverageNativeDtypeMask(row), the live native mask effectiveKernelSpecDtypes()
// derives from, reads the op registry: it is runtime (dispatch/KernelLaneCoverage.h), and
// effectiveKernelSpecDtypes() asks it through the native.dtypeMask emission oracle
// (RuntimeOracles.h nativeDtypeMask), which records the mask it used (ADR-0192).

// The native-vs-catalog accumulator divergence report. Admission is no
// longer reported here: effectiveKernelSpecDtypes() above is now the single
// source and is always kernelCoverageNativeDtypeMask(row) by construction
// for a resolvable CANONICAL row, so a per-row NATIVE/CATALOG/MISSING/EXTRA
// admission line could never read anything but MISSING=0 EXTRA=0 -- nothing
// left to drift, so nothing left to report. What remains meaningful is the
// REDUCTION accumulator cross-check:
//   ACC_POLICY <row> <dtype> NATIVE_ACC <type> CATALOG_ACC <type>
// one line per (REDUCTION row, dtype) the row's own registered signature
// resolves unambiguously (every input shares one dtype -- sameInputTypes --
// and SAME_AS_INPUT0 -- i.e. the signature's output dtype is exactly that one
// input dtype, with no environment-dependent or multi-input promotion in the
// way; the input count itself does not matter, so REDUCE3's two-same-dtype-
// operand signature qualifies exactly like a one-input reduction's). CATALOG_ACC
// comes from the signature's own KernelComputeType (NATIVE_FLOAT/
// OUTPUT_AGGREGATE/OUTPUT/INTEGRAL all resolve, for one dtype, to
// floatAccumulatorOf's NATIVE_AGGREGATE -- AggregateType<T>::type at the
// DataType level, the rule describeReduceContractCore folds in; DOUBLE/
// PROMOTED/INTEGRAL_ACCUMULATE resolve to their own fixed rule). NATIVE_ACC is
// derivable for a LEGACY row whose legacyFamily is LEGACY_REDUCE_FLOAT,
// LEGACY_REDUCE_SAME, or LEGACY_REDUCE3 -- the op_macros_reduce.h/
// op_macros_special.h families verified to declare `using InterType =
// typename AggregateType<Z or X or Y>::type` unconditionally
// (DECLARE_REDUCE_FLOAT_OP / DECLARE_ACCUMULATION_SIMD_SAFE_OP use Z;
// DECLARE_REDUCE_OP / DECLARE_COMPLEX_ACCUMULATION_SIMD_SAFE_OP use X;
// DECLARE_REDUCE3_OP_WITH_BOOL_SUPPORT / DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT
// use Y, REDUCE3's shared-dtype operand/output type; all collapse to the same
// formula over the one dtype in the SAME_AS_INPUT0 case this function
// requires). Every other row/signature -- CANONICAL reduction wrappers,
// every other legacyFamily, ANY_IN_MASK output signatures
// (reduceFloatFamilyMixedInputSignature's integer/bool input, whose real
// float output is Environment::defaultFloatDataType(), not a static function
// of the input dtype; also REDUCE3's own integer/bool-input
// reduce3AggregateSignature, which is ANY_IN_MASK for that reason), multi-output
// reduceOutputRows rows, and expansion-only rows with no signatures at all --
// emits
//   ACC_POLICY <row> <dtype> UNDERIVABLE <reason>
// (or, with no signature/dtype to anchor it, ACC_POLICY <row> UNDERIVABLE
// <reason>) instead of a guessed accumulator. NORMALIZATION rows (batchnorm,
// layer_norm, rms_norm, ...) are not derived by this report -- see
// catalog-dtype-derivation.md -- and never appear in it.
std::string formatCatalogDtypePolicyReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_NATIVETYPEPOLICY_H
