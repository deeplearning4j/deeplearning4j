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

#ifndef LIBND4J_KERNELSPEC_VENDORACTIVATIONMAP_H
#define LIBND4J_KERNELSPEC_VENDORACTIVATIONMAP_H

#include <graph/kernelspec/EpilogueDescriptor.h>

#include <cstdint>

// ADR-0159 B6 item 4. The shared concept duplicated across vendors is NOT the
// numeric formula itself (oneDNN's dnnl::algorithm + alpha/beta, ACL's
// ActivationLayerInfo + a/b, cuDNN's/MIOpen's activation-mode enums,
// Accelerate's vDSP/vForce function each genuinely differ and are
// reviewed in place -- mkldnnUtils.cpp::onednnActivationAlgorithm,
// aclPrimitives.cpp's AclActivationPrimitive switch, acceleratePrimitives.cpp's
// AccelerateActivationPrimitive switch). What WAS duplicated, as a fact
// restated independently in every one of those switches' `default:`/decline
// branch and in scattered "standalone-only" / "no vendor fuses it" comments,
// is simpler: for central activation A, which vendors have ANY native
// standalone row for it at all, and does that row reproduce native bit-for-
// bit or only under the approximate-transcendental permission
// (NumericsPermission.h). This header is the one registry for THAT fact.
//
// ADR-0184 decision 1 governs what a vendor column may claim: a cell is EXACT
// or APPROXIMATE only when the vendor computes the activation with ONE vendor
// operation (one row = one vendor op). An activation the vendor reaches only by
// chaining two or more of its primitives, or by a vendor primitive plus native
// arithmetic, has no row -- its cell is UNSUPPORTED and the central dispatcher
// runs it natively -- however exactly the chain would reproduce native.
//
// Deliberately NOT a replacement for EpilogueConsumerProfile::activations
// (the FUSED matmul-epilogue bitmask each vendor's own epilogue profile
// declares in mkldnnUtils.cpp / aclPrimitives.cpp / mps_blas.mm):
// fused-epilogue admission also depends on bias/
// residual/pick-rule facts this table does not model, and those profiles stay
// the authority for "can this vendor APPEND activation A after a bias/
// residual inside one fused GEMM call". This table answers
// the narrower, vendor-coverage-only question: "does vendor V have a
// standalone row for A at all, exact or approximate". New standalone
// VendorPrimitive work (ADR-0159 B6 item 2's campaign -- OneDnnEltwisePrimitive,
// AclArithmeticPrimitive, AccelerateActivationPrimitive's one-function-per-row switch,
// NNAPI's fused-activation codes) should extend this table as each vendor
// row lands, rather than re-adding another independent "no mapping for this
// activation family" string.
//
// Populated so far from activations actually verified against a live vendor
// switch or a vendor's own documented enumerator set (NOT inferred from
// memory of unrelated vendors): extend a row only after reading the vendor's
// own switch/enum, the same discipline this header's own rows were built
// under.
namespace sd {
namespace kernelspec {

enum class VendorActivationExactness : uint8_t {
  // The vendor has no native row for this activation; the op runs natively.
  UNSUPPORTED = 0,
  // The vendor's own primitive reproduces native bit-for-bit for the storage
  // type(s) its own admission gate accepts (e.g. FLOAT32-only).
  EXACT = 1,
  // The vendor's own primitive computes the activation under the
  // approximate-transcendental permission (NumericsPermission.h) -- a
  // documented, not silent, relaxation.
  APPROXIMATE = 2,
};

// One row per EpilogueActivation member actually surveyed. Not every vendor
// column need be populated at once; an unsurveyed vendor column stays
// UNSUPPORTED only when the vendor's own enumerator set was checked and
// genuinely has no matching mode (documented per-row below), never as a
// placeholder for "not yet looked at".
struct VendorActivationCoverageRow {
  EpilogueActivation activation;
  VendorActivationExactness oneDnn;
  VendorActivationExactness cuDnn;
  VendorActivationExactness miOpen;
  VendorActivationExactness acl;
  VendorActivationExactness accelerate;
};

// HARD_SIGMOID (ordinal 17): sd_min(1, sd_max(0, (T)0.2f * x + 0.5)).
//   - oneDNN: eltwise_hardsigmoid(alpha=0.2, beta=0.5), standalone-only
//     (mkldnnUtils.cpp onednnActivationAlgorithm) -- APPROXIMATE because the
//     0.2f literal is not bit-exact once rounded into DOUBLE storage (the
//     same header's own doc comment on this case).
//   - cuDNN / MIOpen: neither cudnnActivationMode_t nor miopenActivationMode_t
//     has a clipped-linear/hardsigmoid enumerator -- UNSUPPORTED, verified
//     against the vendor's own enum, not inferred.
//   - ACL: UNSUPPORTED. AclActivationPrimitive's switch (aclPrimitives.cpp) has
//     no HARD_SIGMOID ActivationFunction enumerator and no mapping at all ("a
//     single vendor call would not compute them"), and the former two-pass
//     composition (LINEAR(a=0.2,b=0.5) then LU_BOUNDED_RELU(a=1,b=0), the
//     deleted runArmBoundedAffineActivation) is gone with ADR-0184's
//     no-composed-vendor-primitives rule. Native computes hardsigmoid.
//   - Accelerate: UNSUPPORTED (ADR-0184 decision 1). vDSP has no single
//     clipped-linear function; the deleted form was three vendor calls --
//     vDSP_vsmul(0.2f), vDSP_vsadd(0.5f), vDSP_vclip(0, 1) -- assembling one
//     result, and a lane never composes vendor primitives, however exactly the
//     chain reproduced native. There is no Accelerate row and no HARD_SIGMOID
//     arm in AccelerateActivationPrimitive::run() (acceleratePrimitives.cpp);
//     addActivationRows (accelerateOps.cpp) registers RELU, CLAMP and TANH
//     only, and its accelerateSurveyedApproximate() refuses an activation this
//     column marks UNSUPPORTED, so a row can never be registered for it by
//     accident. Native computes hardsigmoid.
//
// SOFTSIGN (ordinal 18): (T)x / ((T)1 + sd_abs(x)).
//   - oneDNN / cuDNN / MIOpen / ACL: no vendor enumerator computes a
//     division-based softsign -- UNSUPPORTED (EpilogueDescriptor.h's own doc
//     comment on this ordinal already recorded "no standalone vendor row
//     today either" before this table existed).
//   - Accelerate: UNSUPPORTED (ADR-0184 decision 1). The deleted form was
//     vDSP_vabs + vDSP_vsadd(1) + vDSP_vdiv, three vendor calls assembling one
//     result; vDSP has no single softsign function. No row, no SOFTSIGN arm in
//     AccelerateActivationPrimitive::run(); native computes softsign.
//
// RELU (ordinal 0), surveyed against each vendor's own per-vendor activation
// table (the row that vendor's activation primitive reads); no vendor fuses an
// activation into a normalization call, so the coverage fact is the vendor's
// standalone row alone:
//   - oneDNN: kOnednnActivationTable's RELU row (mkldnnUtils.cpp) is admitted
//     standalone over FLOAT32/BFLOAT16/HALF where the CPU's ISA computes
//     them (onednnPrimitives.cpp capability()) -- EXACT.
//   - cuDNN: kCudnnActivationTable's RELU row (cudnnPrimitives.cu) runs
//     standalone through CudnnActivationPrimitive (its storage masks are 0
//     only because that primitive governs its own admission) -- EXACT.
//   - MIOpen: kMiopenActivationTable's RELU row (miopenUtils.h) likewise runs
//     standalone through MiopenActivationPrimitive -- EXACT.
//   - ACL: AclActivationPrimitive's capability() admits RELU (aclPrimitives.cpp,
//     the `case EpilogueActivation::RELU: case EpilogueActivation::CLAMP: ...
//     return "";` admission block), and run() routes RELU through the exact
//     same ACL CLAMP call as the CLAMP case below (low=0, high=+inf) -- EXACT.
//   - Accelerate: ONE vendor call, vDSP_vthr (addActivationRows' "vdsp_relu"
//     entry, accelerateOps.cpp), with `approximate=false` and no vForce
//     transcendental involved -- EXACT.
//
// CLAMP (ordinal 7), surveyed the same way:
//   - oneDNN: kOnednnActivationTable's CLAMP row is WIDE-capable forward
//     (FLOAT32/BFLOAT16/HALF, ISA-gated via isSupportedEltwiseType) -- EXACT.
//   - cuDNN: kCudnnActivationTable's CLAMP row (-> CUDNN_ACTIVATION_CLIPPED_RELU)
//     runs a zero-floor clamp standalone -- EXACT (a nonzero floor is MAPPING:
//     the vendor lacks it).
//   - MIOpen: kMiopenActivationTable's CLAMP row (-> CLIPPED_RELU) runs a
//     zero-floor clamp standalone -- EXACT (a nonzero floor is MAPPING).
//   - ACL: same admission/run block as RELU above, general [clampLow,
//     clampHigh] bounds (not pinned) -- EXACT.
//   - Accelerate: ONE vendor call, vDSP_vclip (addActivationRows'
//     "vdsp_clamp_relu6" entry -- a label that predates the general bounds),
//     `approximate=false`, over the call's own bounds like the other four
//     vendors. Two call shapes run it:
//       * a static clamp (relu6's [threshold, 6], a tArg-bound clipbyvalue's
//         [left, right]): the literal bounds classification folded into
//         clampLow/clampHigh;
//       * a dynamic-bound clamp (clipbyvalue's runtime min/max operands): the
//         bounds are read from the operands, and a pair that is no clamp (an
//         inverted pair, or [0, 0]) declines through
//         kernelspec::resolveValueBakedClamp; the call states no element-value
//         domain (a NaN element passes through unclamped on vendor and native
//         alike).
inline constexpr VendorActivationCoverageRow kVendorActivationCoverage[] = {
    {EpilogueActivation::HARD_SIGMOID, VendorActivationExactness::APPROXIMATE, VendorActivationExactness::UNSUPPORTED,
     VendorActivationExactness::UNSUPPORTED, VendorActivationExactness::APPROXIMATE,
     VendorActivationExactness::UNSUPPORTED},
    {EpilogueActivation::SOFTSIGN, VendorActivationExactness::UNSUPPORTED, VendorActivationExactness::UNSUPPORTED,
     VendorActivationExactness::UNSUPPORTED, VendorActivationExactness::UNSUPPORTED,
     VendorActivationExactness::UNSUPPORTED},
    {EpilogueActivation::RELU, VendorActivationExactness::EXACT, VendorActivationExactness::EXACT,
     VendorActivationExactness::EXACT, VendorActivationExactness::EXACT,
     VendorActivationExactness::EXACT},
    {EpilogueActivation::CLAMP, VendorActivationExactness::EXACT, VendorActivationExactness::EXACT,
     VendorActivationExactness::EXACT, VendorActivationExactness::EXACT,
     VendorActivationExactness::EXACT},
};
inline constexpr size_t kVendorActivationCoverageCount =
    sizeof(kVendorActivationCoverage) / sizeof(kVendorActivationCoverage[0]);

// Linear scan (table is small and grows incrementally with real survey work,
// never a per-call hot path -- every caller is a one-time admission/profile
// build, same cost class as the EpilogueConsumerProfile construction this
// complements). Returns nullptr when `activation` has not been surveyed yet.
inline const VendorActivationCoverageRow* vendorActivationCoverageOf(EpilogueActivation activation) {
  for (size_t i = 0; i < kVendorActivationCoverageCount; ++i)
    if (kVendorActivationCoverage[i].activation == activation) return &kVendorActivationCoverage[i];
  return nullptr;
}

// ─── per-vendor enum/parameter translation engine ──────────────────────────
//
// The OTHER half of item 4: the per-vendor switch that turns a central
// EpilogueActivation (plus its offered alpha/scale/clamp parameters) into
// that vendor's own algorithm/mode enumerator and the (param0, param1) pair
// its primitive call takes (oneDNN's dnnl::algorithm+alpha+beta, cuDNN's
// cudnnActivationMode_t+coef, MIOpen's miopenActivationMode_t+args, ACL's
// ActivationFunction+a+b). This stays vendor-SDK-free the same way
// VendorLayoutMap.h's engine does: `Code` is deduced from the caller's own
// vendor enum type, supplied by a table the VENDOR'S OWN utils file declares
// (mkldnnUtils.cpp's kOnednnActivationTable today) -- this header never
// includes dnnl.hpp/cudnn.h/arm_compute headers.
//
// Does NOT model per-case numeric domains (the elements near 0/±inf/NaN where a
// vendor kernel differs from native; capability() declines them) or dtype-coverage gates
// (which storage types a row admits): those are op-specific control flow,
// not a shared "translate this enum" concept, and stay where each vendor
// reviews them (e.g. onednnPrimitives.cpp's OneDnnEltwisePrimitive). What
// this engine centralizes is strictly the enum+parameter TRANSLATION step
// every one of those call sites currently repeats via its own switch before
// doing the (unrelated) domain/coverage admission.
enum class VendorActivationParamRule : uint8_t {
  FIXED,       // (param0, param1) are the row's own fixedParam0/fixedParam1.
  ALPHA,       // param0 = offered.activationAlpha, param1 = fixedParam1.
  SCALE,       // param0 = offered.activationScale, param1 = fixedParam1.
  CLAMP,       // param0 = offered.clampLow, param1 = offered.clampHigh.
  CLAMP_HIGH,  // param0 = offered.clampHigh, param1 = fixedParam1 (MIOpen CLIPPED_RELU: the lower
               // bound is hardwired at 0 by the vendor primitive itself, verified == 0 at admission,
               // so only the upper bound is a vendor call parameter).
};

// Storage-type coverage bits every vendor's admission switch checked by hand
// (oneDNN mkldnnUtils.cpp/onednnPrimitives.cpp's wideStorageOk()/explicit
// FLOAT32-only compares, ACL's own per-case storage gates, ...). Append-only;
// extend only when a vendor row genuinely needs a type not yet listed.
enum : uint8_t {
  VENDOR_ACTIVATION_DTYPE_F32 = 1u << 0,
  VENDOR_ACTIVATION_DTYPE_BF16 = 1u << 1,
  VENDOR_ACTIVATION_DTYPE_HALF = 1u << 2,
};

inline bool vendorActivationDtypeAllowed(uint8_t mask, DataType type) {
  switch (type) {
    case DataType::FLOAT32: return (mask & VENDOR_ACTIVATION_DTYPE_F32) != 0;
    case DataType::BFLOAT16: return (mask & VENDOR_ACTIVATION_DTYPE_BF16) != 0;
    case DataType::HALF: return (mask & VENDOR_ACTIVATION_DTYPE_HALF) != 0;
    default: return false;
  }
}

// Scoped bool-backed enum types for each independently-meaningful boolean column of
// VendorActivationRow below (coordinator review, ADR-0159 B6). A plain `bool` field lets
// a misordered positional initializer compile silently (0/1/true/false all convert to any bool
// slot), landing a literal one slot late. Each column gets its OWN enum class (bool as the
// underlying type is valid since C++11; libnd4j is C++17, CMakeLists.txt:179, so no designated
// initializers are available to fix this a different way). Aggregate-init overload resolution
// then rejects a value of the wrong column's enum type outright, and two adjacent columns can no
// longer be silently transposed by a one-slot shift the way two adjacent plain bools could.
enum class EpilogueFusible : bool { NO = false, YES = true };

template <typename Code>
struct VendorActivationRow {
  EpilogueActivation activation;
  Code code;
  VendorActivationParamRule rule = VendorActivationParamRule::FIXED;
  double fixedParam0 = 0.0;
  double fixedParam1 = 0.0;
  // Counted into the vendor's EpilogueConsumerProfile::activations bitmask
  // (vendorFusibleActivationMask below) -- YES only for a row the vendor
  // actually appends as a post-op of its own matmul/conv call (the region's
  // own CONTRACT_EPILOGUE/1 epilogue).
  EpilogueFusible fusibleAsEpilogue = EpilogueFusible::NO;
  // VENDOR_ACTIVATION_DTYPE_* bits this row's FORWARD (ELEMENTWISE/1 MAP,
  // or the fused-epilogue post-op) admission accepts. 0 means "this table
  // does not govern forward admission for this row" (the caller keeps its
  // own extra logic -- e.g. oneDNN LEAKY_RELU's admitEpilogue pick-rule
  // check layered on top of this mask, not replaced by it).
  uint8_t forwardStorageMask = 0;
  // Same, for the ACTIVATION_GRADIENT (backward) admission -- kept separate
  // because forward and backward coverage are NOT always the same row (e.g.
  // oneDNN SOFTPLUS: forward admits FLOAT32/BFLOAT16/HALF, backward admits
  // FLOAT32 only, verified against onednnPrimitives.cpp's own two switches).
  uint8_t backwardStorageMask = 0;
};

template <typename Code>
const VendorActivationRow<Code>* vendorActivationRowOf(const VendorActivationRow<Code>* table, size_t count,
                                                         EpilogueActivation activation) {
  for (size_t i = 0; i < count; ++i)
    if (table[i].activation == activation) return &table[i];
  return nullptr;
}

// Resolves (param0, param1) for `row` against `offered`, per its rule.
template <typename Code>
void vendorActivationParams(const VendorActivationRow<Code>& row, const EpilogueDescriptor& offered, double& param0,
                            double& param1) {
  switch (row.rule) {
    case VendorActivationParamRule::ALPHA:
      param0 = offered.activationAlpha;
      param1 = row.fixedParam1;
      return;
    case VendorActivationParamRule::SCALE:
      param0 = offered.activationScale;
      param1 = row.fixedParam1;
      return;
    case VendorActivationParamRule::CLAMP:
      param0 = offered.clampLow;
      param1 = offered.clampHigh;
      return;
    case VendorActivationParamRule::CLAMP_HIGH:
      param0 = offered.clampHigh;
      param1 = row.fixedParam1;
      return;
    case VendorActivationParamRule::FIXED:
      param0 = row.fixedParam0;
      param1 = row.fixedParam1;
      return;
  }
  param0 = row.fixedParam0;
  param1 = row.fixedParam1;
}

// The epilogueActivationBit() mask of every row with fusibleAsEpilogue set --
// replaces a vendor profile's own hand-listed `epilogueActivationBit(A) |
// epilogueActivationBit(B) | ...` literal.
template <typename Code>
constexpr uint32_t vendorFusibleActivationMask(const VendorActivationRow<Code>* table, size_t count) {
  uint32_t mask = 0;
  for (size_t i = 0; i < count; ++i)
    if (table[i].fusibleAsEpilogue == EpilogueFusible::YES) mask |= epilogueActivationBit(table[i].activation);
  return mask;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDORACTIVATIONMAP_H
