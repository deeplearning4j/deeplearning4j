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

#include <graph/LegacyOpTypeCodes.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <graph/kernelspec/TransientElementwiseRow.h>

#include <sstream>

namespace sd {
namespace kernelspec {

namespace {

// kernelDTypeMaskName renders any bit combination; passing one bit back the
// single DataType spelling (e.g. "F32") kernelDTypeBitNames() already names.
std::string singleDtypeName(uint32_t bit) { return kernelDTypeMaskName(bit); }

// The reverse of kernelDTypeBitToDataType: the one KDT_* spelling a derived
// DataType (e.g. a resolved accumulator) renders as. "?" for a DataType
// kernelDTypeBitNames() carries no bit for (never expected: every
// DataType this file derives an accumulator into is itself read from a
// KernelDTypeMask bit in the same table).
std::string dataTypeName(DataType dt) {
  for (const auto& bit : kernelDTypeBitNames())
    if (kernelDTypeBitToDataType(bit.first) == dt) return kernelDTypeMaskName(bit.first);
  return "?";
}

// See NativeTypePolicy.h's doc comment on CATALOG_ACC. Every compute kind a
// REDUCTION row's signature can declare, resolved for one dtype under the
// SAME_AS_INPUT0/sameInputTypes restriction formatCatalogDtypePolicyReport
// requires before calling this at all -- so `dtype` is simultaneously the
// row's one input dtype and its output dtype.
bool catalogAccumulatorFor(KernelComputeType compute, DataType dtype, DataType& out, std::string& reason) {
  switch (compute) {
    // A REDUCTION row folds in describeReduceContractCore's aggregate, the
    // NATIVE_AGGREGATE rule: FLOAT32 for HALF/BFLOAT16, the 32-bit integer
    // for a narrower integer, unchanged otherwise. OUTPUT/OUTPUT_AGGREGATE
    // convert into `dtype` first, exactly the case this function is
    // restricted to, and INTEGRAL's storage-type arithmetic is the map's,
    // not the fold's.
    case KernelComputeType::NATIVE_FLOAT:
    case KernelComputeType::OUTPUT:
    case KernelComputeType::OUTPUT_AGGREGATE:
    case KernelComputeType::INTEGRAL:
    // Same map contract as INTEGRAL (KernelSpec.h's own doc comment on this
    // value): the two never disagree about `compute`, only about how a
    // function-boundary call narrows. No REDUCTION row declares it today.
    case KernelComputeType::INTEGRAL_AGGREGATE:
      out = floatAccumulatorOf(dtype, FloatAccumulatorPolicy::NATIVE_AGGREGATE);
      return true;
    case KernelComputeType::DOUBLE:
      out = DataType::DOUBLE;
      return true;
    // PROMOTED's documented rule (KernelSpec.h ~186-190) is DOUBLE when any
    // input is DOUBLE, FLOAT32 otherwise -- stated for mixed FLOAT inputs;
    // with the single-input restriction this call is under, "any input" is
    // just `dtype` itself. Declared reachable only in case a future
    // single-input PROMOTED row is registered; none exists in this phase.
    case KernelComputeType::PROMOTED:
      out = floatAccumulatorOf(dtype, FloatAccumulatorPolicy::DOUBLE_OR_FLOAT32);
      return true;
    // Quantized-convolution contract (KernelSpec.h ~203-209): one int32
    // accumulator for every product. Stated for completeness; no REDUCTION
    // row declares it today (QuantizedConvolutionContract.h is CONVOLUTION
    // only), so a REDUCTION row reaching this case is itself worth a report
    // line, not a silent guess.
    case KernelComputeType::INTEGRAL_ACCUMULATE:
      out = DataType::INT32;
      reason = "INTEGRAL_ACCUMULATE is the quantized-convolution contract; unexpected on a REDUCTION row";
      return true;
    // STORAGE (Family 5, KernelSpec.h's own doc comment) computes every
    // operand in its own declared storage type verbatim, with no widened
    // accumulator at all -- no REDUCTION row declares it today (every
    // STORAGE signature registered so far is a COMPARISON-category
    // predicate: Epsilon/MatchCondition/MatchConditionBool), so a REDUCTION
    // row reaching this case is itself worth a report line, exactly like
    // INTEGRAL_ACCUMULATE's own "unexpected" case just above, not a silent
    // guess at what accumulator it would need.
    case KernelComputeType::STORAGE:
      reason = "STORAGE computes every operand in its own declared storage type with no accumulator; unexpected on "
               "a REDUCTION row";
      return false;
  }
  reason = "unhandled KernelComputeType";
  return false;
}

// See NativeTypePolicy.h's doc comment on NATIVE_ACC. Verified directly from
// ops/op_macros_reduce.h: DECLARE_REDUCE_FLOAT_OP and
// DECLARE_ACCUMULATION_SIMD_SAFE_OP (LEGACY_REDUCE_FLOAT's two kernel
// shapes) both declare `using InterType = typename AggregateType<Z>::type;`
// unconditionally; DECLARE_REDUCE_OP and
// DECLARE_COMPLEX_ACCUMULATION_SIMD_SAFE_OP (LEGACY_REDUCE_SAME) both
// declare `using InterType = typename AggregateType<X>::type;`
// unconditionally. ops/op_macros_reduce.h's DECLARE_REDUCE3_OP_WITH_BOOL_SUPPORT
// and ops/op_macros_special.h's DECLARE_DISTANCE_OP_WITH_BOOL_SUPPORT (both
// LEGACY_REDUCE3 kernel shapes -- ManhattanDistance/EuclideanDistance/Dot use
// the latter, CosineSimilarity/CosineDistance/JaccardDistance the former)
// likewise declare `using InterType = typename AggregateType<Y>::type;`
// unconditionally, where Y is reduce3's shared operand/output storage type.
// Under the SAME_AS_INPUT0/sameInputTypes restriction formatCatalogDtypePolicyReport
// requires before calling this, every input and the output all equal `dtype`
// (X and Z for REDUCE_FLOAT/REDUCE_SAME; both reduce3 operands and Y for
// REDUCE3), so all three families resolve to the same formula here.
bool nativeAccumulatorFor(const KernelSpec& row, DataType dtype, DataType& out, std::string& reason) {
  if (row.identity != KernelIdentityKind::LEGACY) {
    reason = "row identity is " + std::string(kernelIdentityKindName(row.identity)) +
             ", not LEGACY; no op_macros_reduce.h macro binding is verified for a non-legacy-wrapped row in this phase";
    return false;
  }
  if (row.legacyFamily == graph::LEGACY_REDUCE_FLOAT || row.legacyFamily == graph::LEGACY_REDUCE_SAME ||
      row.legacyFamily == graph::LEGACY_REDUCE3) {
    out = floatAccumulatorOf(dtype, FloatAccumulatorPolicy::NATIVE_AGGREGATE);
    return true;
  }
  reason = "legacyFamily " + std::to_string(row.legacyFamily) +
           " has no op_macros_reduce.h InterType rule verified in this phase "
           "(only LEGACY_REDUCE_FLOAT/LEGACY_REDUCE_SAME/LEGACY_REDUCE3 are confirmed from source)";
  return false;
}

// The input dtype bits for which this signature's output dtype is the one input
// dtype itself -- the restriction NativeTypePolicy.h's ACC_POLICY doc comment
// states. Every bit of a sameInputTypes / SAME_AS_INPUT0 signature: input
// *count* does not matter there, reduce3FloatSignature's two operands
// (sig.inputs.size() == 2) share the exact same mask via sameInputTypes, so
// they anchor to one dtype exactly as unambiguously as a one-input reduction's
// signature does. And the diagonal (an input bit that is also an output bit)
// of a one-input OUTPUT_AGGREGATE signature, whose X == Z instantiation is
// that same single-dtype case (reduceFloatFamilyFloatInputSignature). Every
// other bit -- an ANY_IN_MASK output independent of the input, a multi-input
// promotion, reduce3AggregateSignature's integer X -- stays ambiguous.
uint32_t singleDtypeBits(const KernelTypeSignature& sig) {
  if (sig.inputs.empty() || !sig.sameInputTypes) return 0;
  if (sig.outputRule == KernelOutputRule::SAME_AS_INPUT0) return sig.inputs[0];
  if (sig.compute == KernelComputeType::OUTPUT_AGGREGATE && sig.outputRule == KernelOutputRule::ANY_IN_MASK &&
      sig.inputs.size() == 1)
    return sig.inputs[0] & sig.output;
  return 0;
}

void appendAccPolicyLinesForRow(std::ostringstream& out, const KernelSpec& row) {
  if (row.category != KernelCategory::REDUCTION) return;
  if (!row.reduction.present) {
    out << "ACC_POLICY " << row.name
        << " UNDERIVABLE row has no (init,combine,finalize) triple (expansion-only or multi-output member row)\n";
    return;
  }
  if (row.signatures.empty()) {
    out << "ACC_POLICY " << row.name << " UNDERIVABLE row declares no typed signatures\n";
    return;
  }
  for (const KernelTypeSignature& sig : row.signatures) {
    const uint32_t single = singleDtypeBits(sig);
    for (const auto& bit : kernelDTypeBitNames()) {
      if (((sig.inputs.empty() ? 0u : sig.inputs[0]) & bit.first) == 0) continue;
      if ((single & bit.first) == 0) {
        out << "ACC_POLICY " << row.name << " " << singleDtypeName(bit.first)
            << " UNDERIVABLE signature output is independent of input dtype (ANY_IN_MASK) or multi-input; "
               "not statically resolvable to one dtype\n";
        continue;
      }
      const DataType dtype = kernelDTypeBitToDataType(bit.first);
      if (dtype == DataType::UNKNOWN) continue;
      DataType catalogAcc = DataType::UNKNOWN;
      std::string catalogReason;
      if (!catalogAccumulatorFor(sig.compute, dtype, catalogAcc, catalogReason)) {
        out << "ACC_POLICY " << row.name << " " << singleDtypeName(bit.first) << " UNDERIVABLE " << catalogReason
            << "\n";
        continue;
      }
      DataType nativeAcc = DataType::UNKNOWN;
      std::string nativeReason;
      if (!nativeAccumulatorFor(row, dtype, nativeAcc, nativeReason)) {
        out << "ACC_POLICY " << row.name << " " << singleDtypeName(bit.first) << " UNDERIVABLE " << nativeReason
            << "\n";
        continue;
      }
      if (!catalogReason.empty()) {
        // INTEGRAL_ACCUMULATE's defensive branch above: still resolved to a
        // value, but worth flagging rather than rendering a silent match.
        out << "ACC_POLICY " << row.name << " " << singleDtypeName(bit.first) << " UNDERIVABLE " << catalogReason
            << "\n";
        continue;
      }
      out << "ACC_POLICY " << row.name << " " << singleDtypeName(bit.first) << " NATIVE_ACC "
          << dataTypeName(nativeAcc) << " CATALOG_ACC " << dataTypeName(catalogAcc) << "\n";
    }
  }
}

}  // namespace

uint32_t effectiveKernelSpecDtypes(const KernelSpec* row) {
  if (row == nullptr) return 0;
  // NATIVE_FUSED rows have neither a descriptor nor a legacy family/opNum
  // tuple to derive from, so they keep the hand mask unconditionally.
  if (row->identity != KernelIdentityKind::CANONICAL && row->identity != KernelIdentityKind::LEGACY)
    return row->dtypes;
  // Synthetic transient rows (TransientElementwiseRow.h) default to CANONICAL
  // with a synthetic hash (or 0) that backs no registered DeclarableOp; they
  // keep their declared dtypes mask (TransientElementwiseRow.h contract) while
  // every registered CANONICAL row keeps live DECLARE_TYPES admission below.
  if (row->identity == KernelIdentityKind::CANONICAL &&
      ((row->descriptorHash != 0 && resolvedRowByHash(row->descriptorHash) == row) ||
       (row->descriptorHash == 0 && resolvedRowByName(row->name) == row)))
    return row->dtypes;
  const uint32_t native = nativeDtypeMask(*row);
  if (row->identity == KernelIdentityKind::CANONICAL)
    // CANONICAL: native is this exact op's own real DECLARE_TYPES (probed
    // through its OpDescriptor), the one source of admission (ADR-0203
    // section 8, "One source per dtype fact"). row->dtypes is a body claim
    // or a sweep set, never admission: an op this build excludes admits
    // nothing, and a registered row native refuses at every sample is the
    // catalog issue NATIVE_REFUSES_EVERY_SAMPLE, not a hand-mask fallback.
    return native;
  // LEGACY (fusedMemberLegacySpec family, legacyRow()/legacyScalarRow()/
  // legacyPairwiseRow()/legacyBroadcastRow()/legacyRandomRow() callers):
  // legacyFamilyNativeDtypeMask() (KernelLaneCoverage.cpp) keys off the
  // SD_COVERAGE_LEGACY(...) family table by family code alone, one shared
  // TYPE_LIST per family. That list is the family's compute/dispatch type
  // set, not necessarily every member opNum's legitimate *storage* set --
  // e.g. LEGACY_RANDOM's SD_FLOAT_TYPES is the draw/compute type every
  // random functor dispatches in, but several opNums (BernoulliDistribution,
  // BinomialDistribution(Ex), LogNormalDistribution, TruncatedNormalDistribution,
  // AlphaDropOut) legitimately convert-on-store into a wider KDT_COMMON_TYPES
  // output, per legacyRow()'s own KDT_COMMON_TYPES default and this file's
  // "Widen only" rule. A pure override would silently narrow those opNums'
  // admission to float-only. Union with the hand mask instead: never
  // narrower than whichever of the two is wider. A row that needs the
  // family list's narrower set (PoissonDistribution, legacy Linspace) keeps
  // it narrow by also hand-setting .dtypes() to that same narrower value, so
  // the union still lands on the narrow value for those rows specifically.
  return native | row->dtypes;
}

std::string formatCatalogDtypePolicyReport() {
  registerBuiltinKernelSpecs();
  std::ostringstream out;
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    appendAccPolicyLinesForRow(out, *row);
  }
  return out.str();
}

}  // namespace kernelspec
}  // namespace sd
