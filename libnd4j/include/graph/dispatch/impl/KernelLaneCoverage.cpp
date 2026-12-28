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

#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/KernelLaneCoverageSlot.h>
#include <graph/dispatch/NativeIdentityMaskReport.h>
#include <graph/dispatch/LaneSegmentAdmission.h>
#include <graph/dispatch/ArtifactIdentitySlot.h>
#include <graph/dispatch/RuntimeOracleLive.h>
#include <graph/kernelspec/DecodeCriticalOps.h>
#include <graph/kernelspec/Fp8LegalizedCall.h>
#include <graph/dispatch/DerivedDelegationHelper.h>
#include <graph/dispatch/CoverageSweepFingerprint.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/LaneReRegistration.h>
#include <graph/kernelspec/LegacyIdentityKeys.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/kernelspec/OperandTypeSample.h>
#include <graph/kernelspec/RoutingIdentityKeys.h>
#include <graph/dispatch/CoverageCellRoutePolicy.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowGraphDispatch.h>
#include <graph/kernelspec/ProgramPrimitives.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
// The checkable-only lanes' registrars (RowDispatch.h section 6b). The row-level
// census below calls them so those lanes are present whether or not their own
// file-scope initializer has run, as KernelSpecConsistency.cpp's
// ensureCheckableLaneMetadataRegistered does for the catalog gate.
#include <graph/kernelspec/AclLaneMetadata.h>
#include <graph/kernelspec/NnapiLaneMetadata.h>
// ProbeExtents is only forward-declared in KernelLaneCoverage.h; its
// complete definition lives in the reference lane's own header (moved out of
// RowDispatch.h, which every declarable op TU reaches transitively). This
// .cpp needs the complete type to implement the extents-taking overload
// below.
#include <graph/reference/ReferenceSampleInstance.h>
// buildRowSampleInstanceWithOperandType: the cell's whole one-value operand call (cachedEngineLaneCoverage), built at
// its extents with the keyed call's operand type.
#include <graph/reference/DelegationValueSweep.h>
#include <graph/kernelspec/EmissionIdentity.h>
#include <exceptions/ErrorContextProbeGuard.h>
// kEngineStableHlo's lane tables register through ensureStableHloLaneTables()
// (StableHloKernelExprEmitter.h), never a bare file-scope static initializer --
// see that header's doc comment. This is the one call site that makes the
// lane visible to registeredLaneTables() below on a host with no PJRT device
// to ever compile a real TPU segment through TpuGraphBackend. SD_TPU-only:
// this .cpp is shared by every backend, so the TPU header is reachable only
// when this TU itself is a TPU build.
#ifdef SD_TPU
#include <graph/tpu/StableHloKernelExprEmitter.h>
#endif
#include <array/ArrayOptions.h>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <execution/LaunchContext.h>
#include <execution/OpIdentityKey.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/LegalizedOutputAdmission.h>
#include <ops/declarable/LegacyHelperRouting.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/LogicOp.h>
#include <graph/kernelspec/RuntimeOracles.h>
#include <loops/legacy_ops.h>
#include <types/types.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/shape.h>
#include <graph/Context.h>
#include <graph/NativeSlotRegion.h>
#include <graph/DspDiagnostics.h>
#include <graph/GraphBackendNames.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <system/Environment.h>
#include <system/config/DispatchEpoch.h>
#include <memory/MemoryUtils.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <unordered_map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace sd {
namespace kernelspec {

// See NativeTypePolicy.h's doc comment for the full precedence rule. Shared
// by nativeCoverageIdentities, kernelCoverageProbeInputTypes,
// kernelCoverageProbeOutputType and kernelCoverageNativeDtypeMask below --
// the single derivation that replaces their three previously-independent
// "position 0 is the cell" rules.
KernelDtypeCell kernelCoverageDtypeCell(const KernelSpec* row) {
  if (row == nullptr) return KernelDtypeCell{false, 0};
  if (row->sampleDTypeArgumentCount > 0) return KernelDtypeCell{true, 0};
  if (row->sourceCoordKind == SourceCoordKind::INDIRECT) {
    const IndexMovement& im = row->indexMovement;
    if (im.direction == IndexDirection::SCATTER && im.updatesOperand >= 0)
      return KernelDtypeCell{false, im.updatesOperand};
    if (im.direction != IndexDirection::SCATTER && im.dataOperand >= 0)
      return KernelDtypeCell{false, im.dataOperand};
  }
  if (row->layoutDataInput != 0) {
    const int idx = row->layoutDataInput < 0 ? row->numInputs - 1 : row->layoutDataInput;
    if (idx >= 0) return KernelDtypeCell{false, idx};
  }
  if (row->numInputs <= 0) return KernelDtypeCell{true, 0};
  for (int i = 0; i < row->numInputs; ++i) {
    bool pinned = false;
    for (const auto& lit : row->literalIntInputs) {
      if (lit.operandIndex == i && !lit.atProbeDType) {
        pinned = true;
        break;
      }
    }
    if (!pinned) return KernelDtypeCell{false, i};
  }
  return KernelDtypeCell{true, 0};
}

// ADR-0151 section 3: the shared census/ledger cell-key resolver (see
// NativeTypePolicy.h's doc comment). A row's own kernelCoverageDtypeCell is
// authoritative when a row is registered; with no row yet, fall back to the
// pre-row convention read from the op's REAL descriptor -- zero declared
// inputs names output 0 (a generator), anything else names input 0 -- never
// a hardcoded "always input 0" that would misname a genuinely zero-input op.
KernelDtypeCell resolveCoverageDtypeCell(sd::ops::OpDescriptor* descriptor, const KernelSpec* row) {
  if (row != nullptr) return kernelCoverageDtypeCell(row);
  const bool zeroInputs = descriptor != nullptr && descriptor->getNumberOfInputs() == 0;
  return KernelDtypeCell{zeroInputs, 0};
}

namespace {
// Extracts the token immediately following `marker` in `reason`, up to the
// next ':' or ',' (the delimiter every legality()-sourced message in
// KernelExprEmitter.h uses right after the ExprOp name), trimmed of leading/
// trailing spaces. Empty when `marker` is not present.
std::string extractTokenAfter(const std::string& reason, const std::string& marker) {
  const size_t pos = reason.find(marker);
  if (pos == std::string::npos) return "";
  const size_t start = pos + marker.size();
  const size_t end = reason.find_first_of(":,", start);
  std::string token = reason.substr(start, end == std::string::npos ? std::string::npos : end - start);
  const size_t first = token.find_first_not_of(' ');
  if (first == std::string::npos) return "";
  const size_t last = token.find_last_not_of(' ');
  return token.substr(first, last - first + 1);
}

// The name a verdict's primitive goes by in a cause token.
std::string routePrimitiveName(const RoutePrimitive& primitive) {
  switch (primitive.kind) {
    case RoutePrimitiveKind::EXPR:
      return exprOpName(static_cast<ExprOp>(primitive.ordinal));
    case RoutePrimitiveKind::TENSOR:
      return tensorOpName(static_cast<TensorOp>(primitive.ordinal));
    case RoutePrimitiveKind::REDUCE_MONOID:
      return std::string(tensorOpName(TensorOp::REDUCE)) + " " +
             reduceMonoidName(static_cast<ReduceMonoid>(primitive.ordinal));
    case RoutePrimitiveKind::NONE:
      break;
  }
  return "";
}
}  // namespace

const char* laneCoverageVerdictName(LaneCoverageVerdict v) {
  switch (v) {
    case LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION:
      return "CENTRAL_TYPED_ADMISSION";
    case LaneCoverageVerdict::SUPPLY:
      return "SUPPLY";
    case LaneCoverageVerdict::DECLINE:
      return "DECLINE";
    case LaneCoverageVerdict::NATIVE_DEFERRED:
      return "NATIVE_DEFERRED";
    case LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED:
      return "DEVICE_BUILD_UNVERIFIED";
  }
  return "DECLINE";
}

const char* coverageCheckpointName(CoverageCheckpoint checkpoint) {
  switch (checkpoint) {
    case CoverageCheckpoint::UNSET: return "UNSET";
    case CoverageCheckpoint::ADMITTED: return "ADMITTED";
    case CoverageCheckpoint::PROBE: return "PROBE";
    case CoverageCheckpoint::NATIVE_DEFERRED: return "NATIVE_DEFERRED";
    case CoverageCheckpoint::ROW_DISPATCH: return "ROW_DISPATCH";
    case CoverageCheckpoint::OP_CONTRACT: return "OP_CONTRACT";
    case CoverageCheckpoint::LANE_SUPPLY: return "LANE_SUPPLY";
    case CoverageCheckpoint::DEVICE: return "DEVICE";
    case CoverageCheckpoint::STAGE_PLAN: return "STAGE_PLAN";
    case CoverageCheckpoint::POLICY: return "POLICY";
    case CoverageCheckpoint::BACKEND_STAGE: return "BACKEND_STAGE";
  }
  THROW_EXCEPTION("coverageCheckpointName: unknown CoverageCheckpoint");
  return "";
}

std::string classifyLaneCoverageCause(const KernelSpec* row, LaneCoverageVerdict verdict, const std::string& reason) {
  if (verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION) return "";
  if (row == nullptr) return "NO_ROW";
  // A native-deferred row (runs via a NativeSlotExecutor callback inside
  // this lane's segment, never through this lane's own kernel lowering) is
  // its own stable cause bucket -- never folded into DECLINE's token/
  // template parsing below, and never counted as a TOKEN_MISSING/TEMPLATE
  // fix target since there is no lane-lowering bug to fix for these rows.
  if (verdict == LaneCoverageVerdict::NATIVE_DEFERRED) return "NATIVE_DEFERRED:" + row->name;
  // Same stable, row-keyed bucket pattern as NATIVE_DEFERRED above: the
  // verbose "<lane> admits <row> ... but requires a live device/runtime ..."
  // explanation lives in `reason` (and the JSON export's own "reason" field);
  // `cause` stays a short, parseable token so this verdict is never folded
  // into the generic TEMPLATE:<category>:UNSPECIFIED bucket below, which
  // would lose the distinction entirely.
  if (verdict == LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED) return "DEVICE_BUILD_UNVERIFIED:" + row->name;
  if (reason.empty()) {
    return verdict == LaneCoverageVerdict::SUPPLY ? "NATIVE_SLOT:" + row->name : "PROBE_EMPTY_REASON";
  }
  // ADR-0141 gate visibility: probeRowEmission (EmissionProbe.h) ran
  // this lane's REAL emission for this row -- into a disposable, never-
  // executed context -- only after every admission predicate above already
  // answered "legal", then converted a throw or a failed verify into this
  // decline. That disagreement (predicates said yes, the lane's own real
  // codegen said no) is a lane bug, never an ordinary coverage gap, so it
  // gets its own stable cause ahead of every text-template match below. The
  // check reads the one fixed prefix probeRowEmission itself writes
  // (kProbeDeclinePrefix) -- a structural marker the probe mechanism
  // controls, not a guess at the lane's own free-form wording that follows
  // it.
  // bindLaneTypes' own marker (RowDispatch.h's kCentralComputeTypePrefix): the
  // central program bound HALF/BFLOAT16 compute for arithmetic. That is a
  // central contract defect wherever it surfaces, including inside a probe's
  // decline, so it is checked first.
  if (reason.find(kCentralComputeTypePrefix) != std::string::npos) return "CENTRAL_COMPUTE_TYPE:" + row->name;
  // checkComposedExprLane's typed dtype-domain check (KernelExprEmitter.h,
  // primitive-dtype-domains.md step 1): a declared REJECT/STORAGE_ONLY cell.
  // Checked by this one structural prefix, never by re-matching the
  // free-form wording that follows it -- the same contract
  // kCentralComputeTypePrefix just used above.
  if (reason.find(kDtypeDomainDeclinePrefix) != std::string::npos) return "DTYPE_DOMAIN:" + row->name;
  if (reason.compare(0, std::strlen(kProbeDeclinePrefix), kProbeDeclinePrefix) == 0)
    return "EMISSION_DEFECT:" + row->name;
  // ADR-0141 "UNSPECIFIED" closure: each of these central mechanisms
  // stamps its own stable prefix at its single declaration site --
  // TensorLaneTable::conversionRejection (KernelTemplates.h), each lane's own
  // bindTypes() compute-width gate (KernelExprEmitter.h's
  // kLaneComputeTypeGatePrefix), operandStorageRejection's
  // roundedOutputRejection path (RowDispatchTemplates.h), and
  // carried::carriedReason (CarriedStageHooks.h) -- so the cause names the
  // mechanism, generically for every lane and row category, instead of
  // falling through to the generic TEMPLATE:<category>:UNSPECIFIED bucket
  // below. LANE_CARRIED_REGION reads its own KIND token (RECURRENT_SCAN,
  // DENSE_RECURRENCE, TRIANGULAR_SOLVE, EINSUM) off the prefix itself, never
  // a second hardcoded list.
  if (reason.find(kLaneTableWidenPrefix) != std::string::npos) return "LANE_TABLE:WIDEN";
  if (reason.find(kLaneTableNarrowPrefix) != std::string::npos) return "LANE_TABLE:NARROW";
  if (reason.find(kLaneComputeTypeGatePrefix) != std::string::npos) return "LANE_COMPUTE_TYPE";
  if (reason.find(kLaneRoundingHeldWidePrefix) != std::string::npos) return "LANE_ROUNDING:HELD_WIDE";
  // Found anywhere, like the markers above: a staged row's admission carries
  // its "stage N: " prefix ahead of the marker.
  const size_t carriedAt = reason.find(carried::kLaneCarriedRegionPrefix);
  if (carriedAt != std::string::npos) {
    const size_t kindEnd = reason.find(':', carriedAt + std::strlen(carried::kLaneCarriedRegionPrefix));
    if (kindEnd != std::string::npos) return reason.substr(carriedAt, kindEnd - carriedAt);
  }
  // Probe failures are explicit, stable categories rather than fabricated
  // token/template failures for families the callback never admitted.
  if (reason.compare(0, 14, "PROBE_MISSING:") == 0 || reason.compare(0, 14, "PROBE_INVALID:") == 0)
    return reason.substr(0, reason.find(' '));
  // legality()'s own four textual templates (KernelExprEmitter.h ~260-273):
  // "<lane> rejects <ExprOp>: ...", "<lane> composes <ExprOp>, ...",
  // "<lane> supplies <ExprOp> from the native kernel, ...",
  // "<lane> cannot emit <ExprOp>: ...". Extract the ExprOp token each
  // template places right after its marker verb.
  std::string op = extractTokenAfter(reason, " rejects ");
  if (!op.empty()) return "TOKEN_MISSING:" + op;
  op = extractTokenAfter(reason, " composes ");
  if (!op.empty()) return "NATIVE_SLOT:" + op;
  op = extractTokenAfter(reason, " supplies ");
  if (!op.empty()) return "NATIVE_SLOT:" + op;
  op = extractTokenAfter(reason, " cannot emit ");
  if (!op.empty()) {
    std::string lower = reason;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("dtype") != std::string::npos || lower.find(" type") != std::string::npos)
      return "TOKEN_DTYPE:" + op;
    return "TOKEN_REJECTED:" + op;
  }
  // No ExprOp-tagged marker matched: a REDUCE/NORM/MATMUL program-level
  // rejection from admitReduceProgram/admitNormProgram/admitContractProgram
  // (and the admitGeometry/admitPasses/requireTokens helpers they call).
  // Label it by the row's own declared program family -- exactly which
  // program family the lane's admission was asked to run -- rather than
  // parsing that free-form prose. Only the convolution schedule's dtype
  // rejections (ConvolutionSchedule.cpp) carry no typed cause yet, so that
  // one cited wording is still matched here.
  return rowTemplateCoverageCause(
      *row, reason.find("convolution schedule needs one float type") != std::string::npos ||
                reason.find("convolution schedule adds a bias of the output type") != std::string::npos ||
                reason.find("transposed convolution schedule reads a numeric input") != std::string::npos);
}

std::string rowTemplateCoverageCause(const KernelSpec& declared, bool convolutionDtypeRejection) {
  const KernelSpec* row = &declared;
  // ADR-0159 Section 3p / ADR-0184 decision 3: a row stating a CTC op is the CTC family (RowProgramKind::CTC), whose
  // central program is the forward-backward lattice of CtcLatticeTemplates.h on a carried region. It is a REDUCTION row
  // only by the category rule, so its reduce program is empty and the REDUCE family would mislabel it
  // TEMPLATE:REDUCE:UNKNOWN.
  if (row->ctcOp != CtcOpKind::NONE) return std::string("TEMPLATE:CTC:") + ctcOpKindName(row->ctcOp);
  // A row-statistics normalization (NormExpansion::DISTILLATION_KL, a REDUCTION row; DISTILLATION_KL_BP, a FUSED_LLM
  // one) has the NORM family's program (RowDispatchSelect.cpp routes it to describeNorm), so a decline of its
  // template is labelled NORM, never the REDUCE family's TEMPLATE:REDUCE:UNKNOWN of a row with no reduction triple.
  const bool rowStatistics = normExpansionIsRowStatistics(row->normExpansion);
  if (row->category == KernelCategory::REDUCTION && !rowStatistics) {
    const ReduceProgram program = reduceProgramOf(*row);
    const char* feature =
        (program.ok() && !program.passes.empty()) ? reduceMonoidName(program.passes.back().monoid) : "UNKNOWN";
    return std::string("TEMPLATE:REDUCE:") + feature;
  }
  if (row->category == KernelCategory::NORMALIZATION || rowStatistics) {
    return std::string("TEMPLATE:NORM:") + normExpansionName(row->normExpansion);
  }
  if (row->category == KernelCategory::MATMUL) {
    return std::string("TEMPLATE:MATMUL:") + matmulExpansionName(row->matmulExpansion);
  }
  if (row->category == KernelCategory::CONVOLUTION) {
    // Structural split, read from the row's own declared expansion (never
    // from matching ConvolutionSchedule's free-form rejection text):
    // convolutionScheduleOf serves CONV_IM2COL_GEMM and DEPTHWISE_IM2COL_GEMM,
    // convolutionGradientScheduleOf their _BP forms, deconvolutionScheduleOf
    // DECONV_GEMM_COL2IM and its _BP form, and dispatchSeparableConvolutionParts
    // (RowDispatch.cpp) SEPARABLE_IM2COL_GEMM and its _BP form -- a depthwise-
    // only separable row (no pointwise operand wired) through the SAME
    // DEPTHWISE_IM2COL_GEMM(_BP) schedule relabeled, a pointwise-wired one
    // through its own staged depthwise-then-pointwise parts. Every other
    // declared expansion (the pooling expansions, IM2COL/COL2IM, ...) can
    // NEVER produce a schedule on any lane, regardless of dtype or device --
    // a row-level fact, not a per-cell one.
    if (row->convolutionExpansion != ConvolutionExpansion::CONV_IM2COL_GEMM &&
        row->convolutionExpansion != ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM &&
        row->convolutionExpansion != ConvolutionExpansion::CONV_IM2COL_GEMM_BP &&
        row->convolutionExpansion != ConvolutionExpansion::DEPTHWISE_IM2COL_GEMM_BP &&
        row->convolutionExpansion != ConvolutionExpansion::SEPARABLE_IM2COL_GEMM &&
        row->convolutionExpansion != ConvolutionExpansion::SEPARABLE_IM2COL_GEMM_BP &&
        row->convolutionExpansion != ConvolutionExpansion::DECONV_GEMM_COL2IM &&
        row->convolutionExpansion != ConvolutionExpansion::DECONV_GEMM_COL2IM_BP)
      return std::string("TEMPLATE:CONVOLUTION:UNSCHEDULED_EXPANSION:") +
             convolutionExpansionName(row->convolutionExpansion);
    // The expansion IS one ConvolutionSchedule serves, so this decline comes
    // from a later check inside convolutionScheduleOf (geometry, groups,
    // weight layout, bias count, or dtype). Only the dtype rejections
    // (ConvolutionSchedule.cpp ~190-197) are told apart, and the caller says
    // whether this decline is one of them.
    if (convolutionDtypeRejection)
      return std::string("TEMPLATE:CONVOLUTION:DTYPE:") + convolutionExpansionName(row->convolutionExpansion);
    return std::string("TEMPLATE:CONVOLUTION:") + convolutionExpansionName(row->convolutionExpansion);
  }
  return std::string("TEMPLATE:") + kernelCategoryName(row->category) + ":UNSPECIFIED";
}

std::string typedLaneCoverageCause(const KernelSpec& row, const RouteVerdict& admission) {
  const std::string primitive = routePrimitiveName(admission.primitive());
  switch (admission.cause()) {
    case RouteCause::CENTRAL_COMPUTE_TYPE:
      return "CENTRAL_COMPUTE_TYPE:" + row.name;
    case RouteCause::DTYPE_DOMAIN:
      return "DTYPE_DOMAIN:" + row.name;
    case RouteCause::EMISSION_DEFECT:
      return "EMISSION_DEFECT:" + row.name;
    case RouteCause::LANE_TABLE_WIDEN:
      return "LANE_TABLE:WIDEN";
    case RouteCause::LANE_TABLE_NARROW:
      return "LANE_TABLE:NARROW";
    case RouteCause::LANE_COMPUTE_TYPE:
      return "LANE_COMPUTE_TYPE";
    case RouteCause::LANE_ROUNDING_HELD_WIDE:
      return "LANE_ROUNDING:HELD_WIDE";
    case RouteCause::CARRIED_REGION:
      if (!admission.token().empty()) return carried::kLaneCarriedRegionPrefix + admission.token();
      break;
    case RouteCause::LIBRARY_LIMIT:
      if (!admission.token().empty()) return "LIBRARY_LIMIT:" + admission.token();
      break;
    case RouteCause::DEVICE_LIMIT:
    case RouteCause::PRIMITIVE_DEVICE:
      if (admission.hasCapability())
        return std::string("DEVICE_LIMIT:") +
               deviceCapabilityName(static_cast<DeviceCapability>(admission.capability()));
      if (admission.cause() == RouteCause::PRIMITIVE_DEVICE && !primitive.empty()) return "TOKEN_REJECTED:" + primitive;
      break;
    case RouteCause::PRIMITIVE_REJECTED:
    case RouteCause::PRIMITIVE_UNREACHABLE:
      if (!primitive.empty()) return "LANE_REJECT:" + primitive;
      break;
    case RouteCause::PRIMITIVE_COMPOSED:
      if (!primitive.empty()) return "NATIVE_SLOT:" + primitive;
      break;
    case RouteCause::PRIMITIVE_DTYPE:
      if (!primitive.empty()) return "TOKEN_DTYPE:" + primitive;
      break;
    case RouteCause::PRIMITIVE_ADMISSION:
      if (!primitive.empty()) return "TOKEN_REJECTED:" + primitive;
      break;
    default:
      break;
  }
  return rowTemplateCoverageCause(row, admission.cause() == RouteCause::CONVOLUTION_DTYPE);
}

const char* laneDeclineKindName(LaneDeclineKind k) {
  switch (k) {
    case LaneDeclineKind::EMISSION_DEFECT: return "EMISSION_DEFECT";
    case LaneDeclineKind::NOT_IMPLEMENTED: return "NOT_IMPLEMENTED";
    case LaneDeclineKind::DTYPE_NARROWED: return "DTYPE_NARROWED";
    case LaneDeclineKind::LANE_LIMIT: return "LANE_LIMIT";
    case LaneDeclineKind::OTHER: return "OTHER";
  }
  return "OTHER";
}

namespace {
bool causeStartsWith(const std::string& cause, const char* prefix) {
  const size_t len = std::strlen(prefix);
  return cause.compare(0, len, prefix) == 0;
}
}  // namespace

// Maps classifyLaneCoverageCause's own structured cause token -- never the
// lane's free-form `reason` prose -- onto one of the four decline kinds the
// gate/report groups by (ADR-0141 taxonomy). Every mapping below
// reads a fact classifyLaneCoverageCause already derived structurally
// (the probe's fixed prefix, the row's declared program family/expansion,
// or a device/library capability token); the single documented exception is
// TOKEN_DTYPE/TEMPLATE:CONVOLUTION:DTYPE, which classifyLaneCoverageCause
// itself only reaches via one cited text match (see above and
// KernelExprEmitter.h's "cannot emit ...: dtype/type" templates) because no
// structured field exists there either -- this function still dispatches on
// that already-resolved cause token, not on the text a second time.
//
// Kept as OTHER (no cause-kind fits, and the detailed cause token keeps
// describing it): NO_ROW, ROW_DTYPE_MASK, PROBE_MISSING:*, PROBE_INVALID:*,
// LANE_REJECT:*, TEMPLATE:REDUCE:*, TEMPLATE:NORM:*, TEMPLATE:MATMUL:*,
// TEMPLATE:CONVOLUTION:<serviceable expansion, non-dtype>,
// TEMPLATE:<other category>:UNSPECIFIED, CENTRAL_NO_PROGRAM's siblings that
// are not DECLINE verdicts at all (NATIVE_DEFERRED:*, DEVICE_BUILD_
// UNVERIFIED:*), and PROBE_EMPTY_REASON (an invalid probe result, not a real
// decline cause).
LaneDeclineKind classifyLaneDeclineKind(const std::string& cause) {
  if (causeStartsWith(cause, "EMISSION_DEFECT:")) return LaneDeclineKind::EMISSION_DEFECT;
  if (cause == "CENTRAL_NO_PROGRAM") return LaneDeclineKind::NOT_IMPLEMENTED;
  if (causeStartsWith(cause, "TOKEN_MISSING:")) return LaneDeclineKind::NOT_IMPLEMENTED;
  if (causeStartsWith(cause, "TEMPLATE:CONVOLUTION:UNSCHEDULED_EXPANSION:"))
    return LaneDeclineKind::NOT_IMPLEMENTED;
  if (causeStartsWith(cause, "CENTRAL_COMPUTE_TYPE:")) return LaneDeclineKind::DTYPE_NARROWED;
  if (causeStartsWith(cause, "DTYPE_DOMAIN:")) return LaneDeclineKind::DTYPE_NARROWED;
  if (causeStartsWith(cause, "TOKEN_DTYPE:")) return LaneDeclineKind::DTYPE_NARROWED;
  if (causeStartsWith(cause, "TEMPLATE:CONVOLUTION:DTYPE:")) return LaneDeclineKind::DTYPE_NARROWED;
  if (causeStartsWith(cause, "DEVICE_LIMIT:")) return LaneDeclineKind::LANE_LIMIT;
  if (causeStartsWith(cause, "LIBRARY_LIMIT:")) return LaneDeclineKind::LANE_LIMIT;
  if (causeStartsWith(cause, "TOKEN_REJECTED:")) return LaneDeclineKind::LANE_LIMIT;
  if (causeStartsWith(cause, "NATIVE_SLOT:")) return LaneDeclineKind::LANE_LIMIT;
  return LaneDeclineKind::OTHER;
}

// ADR-0151 section 3: shared identity/dtype key construction (declared in
// KernelLaneCoverage.h), used by both this file's census enumeration
// (nativeCoverageIdentities below) and the native execution ledger
// (graph/kernelspec/OpCoverageLedger.cpp) so the two can never name a cell
// differently. Defined here, outside the anonymous namespace below, so other
// translation units can link against them.
const std::vector<std::pair<DataType, std::string>>& nativeCoverageDtypes() {
  static const std::vector<std::pair<DataType, std::string>> cached = [] {
    std::vector<std::pair<DataType, std::string>> types;
    // kernelDTypeBitNames() also lists unnamed mask bits (BIT_n) so ROW manifests
    // cannot lose a declared bit. They bind no DataType: a native descriptor that
    // accepts ANY would "match" UNKNOWN once per such bit and invent phantom dtypes.
    for (const auto& bit : kernelDTypeBitNames()) {
      const DataType type = kernelDTypeBitToDataType(bit.first);
      if (type != DataType::UNKNOWN) types.emplace_back(type, bit.second);
    }
    // Native descriptors are not restricted to the emitter's KDT_* universe: the string storages have no bit (the
    // FP8 storages do, KDT_F8 / KDT_F8_E5M2, and come from the table above).
    types.emplace_back(DataType::UTF8, "UTF8");
    types.emplace_back(DataType::UTF16, "UTF16");
    types.emplace_back(DataType::UTF32, "UTF32");
    return types;
  }();
  return cached;
}

// ADR-0151 section 3: the one placeholder token both this function's own
// "no native coverage dtype matched" fallback and the census's own
// empty-dtype-mask cell (nativeCoverageIdentities below, dtypes.empty())
// use for the "no concrete per-element dtype" concept. One symbol so the
// execution ledger (which names a cell through this function --
// OpCoverageLedger.cpp's recordOpExecution/recordLegacyOpExecution) and the
// census (which names the same empty-mask cell directly) can never spell
// that concept two different ways ("UNKNOWN" vs "NONE") and fail to join.
const char* const kNoCoverageDtypeToken = "NONE";

std::string nativeCoverageDtypeName(DataType dtype) {
  for (const auto& entry : nativeCoverageDtypes())
    if (entry.first == dtype) return entry.second;
  return kNoCoverageDtypeToken;
}

std::string nativeCoverageDeclarableKey(const std::string& primaryOpName) {
  // ADR-0167: delegates to the leaf-header format so the census and the
  // RoutingPolicy registry (which cannot include this heavy header from its
  // eager-dispatch call site) can never spell an identity key two ways.
  return sd::execution::declarableIdentityKey(primaryOpName);
}

std::string nativeCoverageLegacyKey(const std::string& family, int opNumber) {
  return sd::execution::legacyIdentityKey(family, opNumber);
}

namespace {
// The bitwise declarable that runs each legacy int kernel
// (ops/declarable/generic/bitwise/*.cpp, BroadcastIntOpsTuple::custom); the
// three int families share this kernel list (loops/legacy_ops.h).
const char* legacyIntKernelDeclarable(const std::string& kernel) {
  static const std::pair<const char*, const char*> kTable[] = {
      {"ShiftLeft", "shift_bits"},          {"ShiftRight", "rshift_bits"},
      {"CyclicShiftLeft", "cyclic_shift_bits"}, {"CyclicShiftRight", "cyclic_rshift_bits"},
      {"IntAnd", "bitwise_and"},            {"IntOr", "bitwise_or"},
      {"IntXor", "bitwise_xor"}};
  for (const auto& entry : kTable)
    if (kernel == entry.first) return entry.second;
  return nullptr;
}

// Native identities, not KernelSpec rows, are the denominator. A legacy alias
// still denotes a separate native entry point; declarable aliases do not.
struct NativeCoverageIdentity {
  std::string key;
  std::string primary;
  std::string family;
  int familyCode = graph::LEGACY_NOT_SET;
  int opNumber = -1;
  std::vector<std::pair<DataType, std::string>> dtypes;
  const KernelSpec* row = nullptr;
  bool legacy = false;
  // A LogicOp subclass (LOGIC_OP_IMPL): a registrar primary with no native body -- LogicOp::validateAndExecute
  // returns BAD_INPUT and SameDiff runs the control flow -- so its kind is LOGIC, never DECLARABLE. Decided by
  // the op's type, never by its name.
  bool logic = false;
};

// The identity kind token every census renderer writes (COVERAGE_NATIVE, export identities, central-program evidence).
const char* nativeCoverageKindName(const NativeCoverageIdentity& identity) {
  return identity.legacy ? "LEGACY" : identity.logic ? "LOGIC" : "DECLARABLE";
}

// Stringize the native switch lists AFTER macro expansion. This consumes the
// very same (number, implementation) lists as dispatch, including selective
// dtype rendering, without a second hand-maintained op-number catalog.
#define SD_COVERAGE_TEXT_IMPL(...) #__VA_ARGS__
#define SD_COVERAGE_TEXT(...) SD_COVERAGE_TEXT_IMPL(__VA_ARGS__)
const std::vector<std::pair<DataType, std::string>>& legacyCoverageDtypesCached(const std::string& nativeTypes) {
  static std::mutex cacheMutex;
  static std::unordered_map<std::string, std::vector<std::pair<DataType, std::string>>> cache;
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    auto found = cache.find(nativeTypes);
    if (found != cache.end()) return found->second;
  }
  std::string compact;
  compact.reserve(nativeTypes.size());
  for (char c : nativeTypes) {
    if (!std::isspace(static_cast<unsigned char>(c))) compact.push_back(c);
  }
  std::vector<std::pair<DataType, std::string>> result;
  for (const auto& type : nativeCoverageDtypes()) {
    const std::string token =
        "(" + (type.first == DataType::FLOAT32 ? "FLOAT32" : DataTypeUtils::asString(type.first)) + ",";
    if (compact.find(token) != std::string::npos) result.push_back(type);
  }
  std::lock_guard<std::mutex> lock(cacheMutex);
  return cache.emplace(nativeTypes, std::move(result)).first->second;
}

std::vector<std::pair<DataType, std::string>> legacyCoverageDtypes(const std::string& nativeTypes) {
  return legacyCoverageDtypesCached(nativeTypes);
}

// Single-source macro table of legacy op families (ADR-0151). Drives
// nativeCoverageIdentities(), nativeCoverageLegacyKeyIndex(), and
// legacyFamilyNativeDtypeMask() so all three enumerate the exact same table
// while the two index builders skip declarable-op enumeration and redundant parsing.
template <typename Fn>
void forEachNativeLegacyFamily(Fn&& fn) {
#define SD_COVERAGE_LEGACY(family, code, list, ...) \
  fn(#family, graph::code, SD_COVERAGE_TEXT(list), SD_COVERAGE_TEXT(__VA_ARGS__))
  SD_COVERAGE_LEGACY(TRANSFORM_SAME, LEGACY_TRANSFORM_SAME, TRANSFORM_SAME_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(TRANSFORM_STRICT, LEGACY_TRANSFORM_STRICT, TRANSFORM_STRICT_OPS, SD_FLOAT_TYPES);
  SD_COVERAGE_LEGACY(TRANSFORM_FLOAT, LEGACY_TRANSFORM_FLOAT, TRANSFORM_FLOAT_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(TRANSFORM_BOOL, LEGACY_TRANSFORM_BOOL, TRANSFORM_BOOL_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(TRANSFORM_ANY, LEGACY_TRANSFORM_ANY, TRANSFORM_ANY_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(SCALAR, LEGACY_SCALAR, SCALAR_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(SCALAR_BOOL, LEGACY_SCALAR_BOOL, SCALAR_BOOL_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(SCALAR_INT, LEGACY_SCALAR_INT, SCALAR_INT_OPS, SD_INTEGER_TYPES);
  SD_COVERAGE_LEGACY(PAIRWISE, LEGACY_PAIRWISE_TRANSFORM, PAIRWISE_TRANSFORM_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(PAIRWISE_BOOL, LEGACY_PAIRWISE_BOOL, PAIRWISE_BOOL_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(PAIRWISE_INT, LEGACY_PAIRWISE_INT, PAIRWISE_INT_OPS, SD_INTEGER_TYPES);
  SD_COVERAGE_LEGACY(BROADCAST, LEGACY_BROADCAST, BROADCAST_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(BROADCAST_BOOL, LEGACY_BROADCAST_BOOL, BROADCAST_BOOL_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(BROADCAST_INT, LEGACY_BROADCAST_INT, BROADCAST_INT_OPS, SD_INTEGER_TYPES);
  SD_COVERAGE_LEGACY(REDUCE_SAME, LEGACY_REDUCE_SAME, REDUCE_SAME_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(REDUCE_FLOAT, LEGACY_REDUCE_FLOAT, REDUCE_FLOAT_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(REDUCE_BOOL, LEGACY_REDUCE_BOOL, REDUCE_BOOL_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(REDUCE_LONG, LEGACY_REDUCE_LONG, REDUCE_LONG_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(REDUCE3, LEGACY_REDUCE3, REDUCE3_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(INDEX_REDUCE, LEGACY_INDEX_REDUCE, INDEX_REDUCE_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(STATS, LEGACY_STATS, SUMMARY_STATS_OPS, SD_COMMON_TYPES);
  SD_COVERAGE_LEGACY(RANDOM, LEGACY_RANDOM, RANDOM_OPS, SD_FLOAT_TYPES);
#undef SD_COVERAGE_LEGACY
#undef SD_COVERAGE_TEXT
#undef SD_COVERAGE_TEXT_IMPL
}

std::vector<NativeCoverageIdentity> nativeCoverageIdentities(size_t& primaryCount, size_t& legacyCount) {
  auto& registrar = ops::OpRegistrator::getInstance();
  auto& specs = KernelSpecRegistry::getInstance();
  std::map<std::string, NativeCoverageIdentity> identities;
  for (const std::string& spelling : registrar.getAllRegisteredOpNames()) {
    auto* op = registrar.getOperation(spelling.c_str());
    if (op == nullptr || op->getOpName() == nullptr) continue;
    const std::string primary = *op->getOpName();
    const std::string key = nativeCoverageDeclarableKey(primary);
    if (identities.count(key) != 0) continue;
    NativeCoverageIdentity identity;
    identity.key = key;
    identity.primary = primary;
    identity.logic = dynamic_cast<ops::LogicOp*>(op) != nullptr;
    auto* descriptor = op->getOpDescriptor();
    identity.row = specs.find(descriptor->getHash());
    // resolveCoverageDtypeCell is the SAME function the execution ledger
    // (DeclarableOp.cpp's opCoverageProbeDtype) calls, so this mask's cell
    // and a recorded execution's cell can never disagree about which
    // operand keys the dtype (ADR-0151 section 3).
    const KernelDtypeCell cell = resolveCoverageDtypeCell(descriptor, identity.row);
    for (const auto& dtype : nativeCoverageDtypes()) {
      // This is the native descriptor's own dtype-cell mask (or output mask
      // for a zero-input generator), NOT a lane's narrower row mask.
      // An FP8 input of a legalized op is accepted by its carrier (LegalizedOutputAdmission.h's static form).
      const bool accepted = cell.isOutput ? descriptor->checkOutputMatch(cell.index, dtype.first)
                                           : sd::ops::mayAdmitLegalizedInputDataType(*descriptor, cell.index,
                                                                                     dtype.first);
      if (accepted) identity.dtypes.push_back(dtype);
    }
    identities.emplace(key, std::move(identity));
  }
  primaryCount = identities.size();
  forEachNativeLegacyFamily([&](const char* family, int code, const char* list, const char* nativeTypes) {
    const std::string text(list);
    const auto& familyDtypes = legacyCoverageDtypesCached(nativeTypes);
    size_t cursor = 0;
    while ((cursor = text.find('(', cursor)) != std::string::npos) {
      const size_t comma = text.find(',', cursor);
      const size_t end = text.find(')', cursor);
      if (comma == std::string::npos || end == std::string::npos || comma > end)
        throw std::runtime_error("malformed native legacy identity list");
      NativeCoverageIdentity identity;
      identity.legacy = true;
      identity.family = family;
      identity.familyCode = code;
      identity.opNumber = std::stoi(text.substr(cursor + 1, comma - cursor - 1));
      identity.primary = text.substr(comma + 1, end - comma - 1);
      identity.primary.erase(std::remove_if(identity.primary.begin(), identity.primary.end(),
          [](unsigned char c) { return std::isspace(c); }), identity.primary.end());
      identity.key = nativeCoverageLegacyKey(identity.family, identity.opNumber);
      identity.dtypes = familyDtypes;
      identity.row = specs.findLegacy(code, identity.opNumber);
      identities.emplace(identity.key, std::move(identity));
      cursor = end + 1;
    }
  });
  legacyCount = identities.size() - primaryCount;
  std::vector<NativeCoverageIdentity> result;
  result.reserve(identities.size());
  for (auto& entry : identities) result.push_back(std::move(entry.second));
  return result;
}

std::string coverageJson(const std::string& value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : value) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 32) {
          const char* hex = "0123456789abcdef";
          out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else out << static_cast<char>(c);
    }
  }
  out << '"';
  return out.str();
}
}  // namespace

// ADR-0151 section 3: legacy-op ledger identity lookup. Built once from
// nativeCoverageIdentities() itself -- the same enumeration the census
// denominator uses -- so a legacy op's ledger identity can never name a key
// the census does not also enumerate.
const std::map<std::pair<int, int>, std::string>& nativeCoverageLegacyKeyIndex() {
  static const std::map<std::pair<int, int>, std::string> index = [] {
    std::map<std::pair<int, int>, std::string> result;
    forEachNativeLegacyFamily([&](const char* family, int code, const char* list, const char*) {
      const std::string text(list);
      const std::string familyStr(family);
      size_t cursor = 0;
      while ((cursor = text.find('(', cursor)) != std::string::npos) {
        const size_t comma = text.find(',', cursor);
        const size_t end = text.find(')', cursor);
        if (comma == std::string::npos || end == std::string::npos || comma > end)
          throw std::runtime_error("malformed native legacy identity list");
        const int opNumber = std::stoi(text.substr(cursor + 1, comma - cursor - 1));
        result.emplace(std::make_pair(code, opNumber), nativeCoverageLegacyKey(familyStr, opNumber));
        cursor = end + 1;
      }
    });
    return result;
  }();
  return index;
}

// ADR-0167 (LegacyIdentityKeys.h). Both answers come from nativeCoverageLegacyKeyIndex() above, the one
// enumeration the census denominator and the execution ledger key with.
bool isNativeCoverageLegacyKey(const std::string& key) {
  static const std::set<std::string> keys = [] {
    std::set<std::string> result;
    for (const auto& entry : nativeCoverageLegacyKeyIndex()) result.insert(entry.second);
    return result;
  }();
  return keys.count(key) != 0;
}

std::string nativeCoverageLegacyKeyFor(int legacyFamily, int legacyOpNum) {
  if (legacyFamily <= 0 || legacyOpNum < 0) return std::string();
  const auto& index = nativeCoverageLegacyKeyIndex();
  const auto found = index.find(std::make_pair(legacyFamily, legacyOpNum));
  return found == index.end() ? std::string() : found->second;
}

std::string coverageRowBaseName(const std::string& rowToken) {
  const size_t at = rowToken.find('@');
  return at == std::string::npos ? rowToken : rowToken.substr(0, at);
}

std::string coverageRowPrimaryIdentity(const std::string& rowToken) {
  const std::string baseRow = coverageRowBaseName(rowToken);
  if (baseRow.empty()) return std::string();
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(baseRow);
  if (row == nullptr) return std::string();
  if (row->descriptorHash != 0) {
    auto* op = ops::OpRegistrator::getInstance().getOperation(row->descriptorHash);
    if (op != nullptr && op->getOpName() != nullptr) return nativeCoverageDeclarableKey(*op->getOpName());
  }
  if (row->legacyFamily != graph::LEGACY_NOT_SET && row->legacyOpNum >= 0) {
    const auto& index = nativeCoverageLegacyKeyIndex();
    const auto found = index.find(std::make_pair(row->legacyFamily, row->legacyOpNum));
    if (found != index.end()) return found->second;
  }
  return std::string();
}

std::string resolveCoverageCellRoutePolicy(const std::string& identityKey,
                                           const std::string& rowName,
                                           const std::string& routeDtype,
                                           const std::string& engine) {
  if (rowName.empty()) return std::string("DEFAULT");
  if (!identityKey.empty()) {
    const std::string byIdentity = sd::kernelspec::describeInLaneRoutePolicy(identityKey, routeDtype, engine);
    if (byIdentity != "DEFAULT") return byIdentity;
  }
  return sd::kernelspec::describeInLaneRoutePolicy(rowName, routeDtype, engine);
}

std::string resolveCoverageCellRoutePolicy(const std::string& identityKey,
                                           const std::string& rowToken,
                                           DataType baseDtype,
                                           DataType targetDtype,
                                           const std::string& keyToken,
                                           const std::string& engine) {
  const std::string rowName = coverageRowBaseName(rowToken);
  const std::string routeDtype =
      targetDtype == DataType::UNKNOWN ? keyToken : nativeCoverageDtypeName(baseDtype);
  return resolveCoverageCellRoutePolicy(identityKey, rowName, routeDtype, engine);
}

namespace {
// (LegacyOpTypeCode family, opNumber) -> "<FAMILY>_<opNumber>_<Functor>", from nativeCoverageIdentities(): the
// family spelling and the functor name are the loops/legacy_ops.h op lists' own, read through the same enumeration
// as the key index above, so no second table of legacy op names exists. The spelling is the one a legacy platform
// helper's op-timing row carries ahead of its "_ENGINE_<X>" suffix (HookedLegacyFamily::prefix, opNum, op name).
const std::map<std::pair<int, int>, std::string>& nativeCoverageLegacyLabelIndex() {
  static const std::map<std::pair<int, int>, std::string> index = [] {
    std::map<std::pair<int, int>, std::string> result;
    size_t primaryCount = 0;
    size_t legacyCount = 0;
    for (const auto& identity : nativeCoverageIdentities(primaryCount, legacyCount)) {
      if (!identity.legacy) continue;
      result.emplace(std::make_pair(identity.familyCode, identity.opNumber),
                     identity.family + "_" + std::to_string(identity.opNumber) + "_" + identity.primary);
    }
    return result;
  }();
  return index;
}
}  // namespace

// LegacyIdentityKeys.h. Unlike the key lookup above this answers the private *_INT family codes (negative
// LegacyOpTypeCode values) too: only LEGACY_NOT_SET and a negative opNum name no legacy op.
const std::string* nativeCoverageLegacyLabelFor(int legacyFamily, int legacyOpNum) {
  if (legacyFamily == graph::LEGACY_NOT_SET || legacyOpNum < 0) return nullptr;
  const auto& index = nativeCoverageLegacyLabelIndex();
  const auto found = index.find(std::make_pair(legacyFamily, legacyOpNum));
  return found == index.end() ? nullptr : &found->second;
}

namespace {
// The primary name `spelling` is registered under, or "" when no declarable op answers to it.
std::string declarablePrimaryName(const std::string& spelling) {
  std::string name = spelling;
  auto* op = ops::OpRegistrator::getInstance().getOperation(name);
  return op == nullptr || op->getOpName() == nullptr ? std::string() : *op->getOpName();
}

// The rows reached by a census legacy identity whose family this artifact's executioner calls no
// eager helper hook for (ops::platforms::eagerLegacyHelperHookExists): the eager level has nowhere to
// honor a rule for that entry point. Read only after the row catalog is registered
// (routingKeyRejection registers it first): before that every identity's row is still unset.
const std::set<std::string>& rowsReachedByUnhookedLegacyIdentity() {
  static const std::set<std::string> rows = [] {
    std::set<std::string> result;
    size_t primaryCount = 0;
    size_t legacyCount = 0;
    for (const auto& identity : nativeCoverageIdentities(primaryCount, legacyCount))
      if (identity.legacy && identity.row != nullptr &&
          !ops::platforms::eagerLegacyHelperHookExists(identity.familyCode))
        result.insert(identity.row->name);
    return result;
  }();
  return rows;
}

// The graph::LEGACY_* family code of a census legacy identity key, or 0 when `key` is not one.
int legacyFamilyCodeOfKey(const std::string& key) {
  for (const auto& entry : nativeCoverageLegacyKeyIndex())
    if (entry.second == key) return entry.first.first;
  return 0;
}
}  // namespace

// ADR-0167 (RoutingIdentityKeys.h): the one key order every routing level resolves.
std::vector<std::string> routingIdentityKeys(int legacyFamily, int legacyOpNum, const std::string& declarableOpName,
                                             const std::string& rowName) {
  std::vector<std::string> keys;
  std::string legacyKey = nativeCoverageLegacyKeyFor(legacyFamily, legacyOpNum);
  if (!legacyKey.empty()) keys.push_back(std::move(legacyKey));
  if (!declarableOpName.empty()) {
    // A rule is stored under the op's primary name (routingKeyRejection), so an op reached under
    // an alias spelling is looked up by its primary too. A name no declarable op answers to (the
    // row name a legacy tuple carries as its op name) keeps its own spelling.
    const std::string primary = declarablePrimaryName(declarableOpName);
    keys.push_back(nativeCoverageDeclarableKey(primary.empty() ? declarableOpName : primary));
  }
  if (!rowName.empty()) keys.push_back(rowName);
  return keys;
}

std::string routingRowNameFor(int legacyFamily, int legacyOpNum, long long declarableDescriptorHash) {
  const KernelSpecRegistry& specs = KernelSpecRegistry::getInstance();
  const KernelSpec* row = nullptr;
  if (legacyFamily > 0 && legacyOpNum >= 0) row = specs.findLegacy(legacyFamily, legacyOpNum);
  if (row == nullptr && declarableDescriptorHash != 0) row = specs.find(static_cast<LongType>(declarableDescriptorHash));
  return row == nullptr ? std::string() : row->name;
}

std::string routingKeyRejection(const std::string& key, bool eagerHelperLevel, std::string* canonicalKey) {
  if (canonicalKey != nullptr) *canonicalKey = key;
  static const std::string kLegacyPrefix = "legacy/";
  static const std::string kDeclarablePrefix = "declarable/";
  if (key.compare(0, kLegacyPrefix.size(), kLegacyPrefix) == 0) {
    if (!isNativeCoverageLegacyKey(key))
      return "names unknown legacy identity '" + key +
             "'. Expected 'legacy/<FAMILY>/<opNumber>' naming a native legacy op of this build (the 'identity' of "
             "its KernelSpec census cell, e.g. legacy/PAIRWISE/<opNumber>)";
    // The eager level honors a legacy rule in the helper hook NativeOpExecutioner calls
    // (OpRegistrator::tryInvokeHelperLegacy / tryInvokeHelperLegacyReduce3). A family without that
    // hook on this artifact has nowhere to honor one.
    if (eagerHelperLevel && !ops::platforms::eagerLegacyHelperHookExists(legacyFamilyCodeOfKey(key)))
      return "names legacy identity '" + key +
             "', whose family has no eager helper hook on this artifact (the hooks are the TRANSFORM_SAME, "
             "TRANSFORM_FLOAT and TRANSFORM_STRICT families on the CPU and CUDA artifacts and REDUCE3 on the CPU "
             "artifact), so the rule could not be honored; use nd4j.dsp.opBackendPriority or nd4j.dsp.opLaneRoute "
             "for this op";
    return std::string();
  }
  if (key.compare(0, kDeclarablePrefix.size(), kDeclarablePrefix) == 0) {
    const std::string spelling = key.substr(kDeclarablePrefix.size());
    const std::string primary = spelling.empty() ? std::string() : declarablePrimaryName(spelling);
    if (primary.empty())
      return "names unknown declarable op '" + key +
             "'. Expected 'declarable/<name>' naming a declarable op registered in this build";
    // Stored under the primary name, the one spelling every level looks an op up by.
    if (canonicalKey != nullptr) *canonicalKey = nativeCoverageDeclarableKey(primary);
    return std::string();
  }
  // A bare key names a KernelSpec row. The catalog registers lazily, so it is registered here:
  // a row rule is validated against the real rows, and every later lookup finds them registered.
  registerBuiltinKernelSpecs();
  const KernelSpec* row = KernelSpecRegistry::getInstance().find(key);
  if (row == nullptr)
    return "names '" + key +
           "', which is neither a census identity (declarable/<name>, legacy/<FAMILY>/<opNumber>) nor a "
           "registered KernelSpec row";
  if (eagerHelperLevel && rowsReachedByUnhookedLegacyIdentity().count(row->name) != 0)
    return "names KernelSpec row '" + key +
           "', which a native legacy entry point without an eager helper hook on this artifact lowers to, so the "
           "rule would hold for the row's declarable ops only; name the declarable op (declarable/<name>) instead";
  if (canonicalKey != nullptr) *canonicalKey = row->name;
  return std::string();
}

namespace {
struct LaneBackendNames {
  std::mutex mutex;
  // (display name, engine) in first-recorded order; a display name recorded
  // with two engines stays as two entries so the audit can name it.
  std::vector<std::pair<std::string, std::string>> names;
};
LaneBackendNames& laneBackendNames() {
  static LaneBackendNames names;
  return names;
}
}  // namespace

void recordLaneBackendName(const std::string& backendDisplayName, const std::string& engine) {
  if (backendDisplayName.empty() || engine.empty()) return;
  LaneBackendNames& registry = laneBackendNames();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const auto& entry : registry.names)
    if (entry.first == backendDisplayName && entry.second == engine) return;
  registry.names.emplace_back(backendDisplayName, engine);
}

// ADR-0151 section 3: a compiled segment only knows its backend's display name
// (GraphBackend::name(), e.g. "Triton GPU"). The name -> engine pairs are
// recorded by the central admission entry points (GraphBackend::laneSlotRejection
// / laneSegmentRejection, RowDispatchBackend.cpp) from the backend's own
// name() and kernelLaneEngine(), so no lane list or backend include exists here.
std::string nativeCoverageLaneNameForBackend(const std::string& backendDisplayName) {
  if (backendDisplayName.empty()) return "";
  LaneBackendNames& registry = laneBackendNames();
  std::lock_guard<std::mutex> lock(registry.mutex);
  for (const auto& entry : registry.names)
    if (entry.first == backendDisplayName) return entry.second;
  return "";
}

std::string nativeCoverageLaneNameForBackendAuditFailures() {
  std::vector<std::pair<std::string, std::string>> names;
  {
    LaneBackendNames& registry = laneBackendNames();
    std::lock_guard<std::mutex> lock(registry.mutex);
    names = registry.names;
  }
  std::string failures;
  const auto fail = [&](const std::string& message) {
    if (!failures.empty()) failures += '\n';
    failures += message;
  };
  for (size_t i = 0; i < names.size(); ++i) {
    RegisteredLaneTables tables;
    if (!findLaneTables(names[i].second, tables))
      fail("backend '" + names[i].first + "' names engine '" + names[i].second + "', which registered no lane tables");
    for (size_t j = i + 1; j < names.size(); ++j)
      if (names[j].first == names[i].first)
        fail("display name '" + names[i].first + "' is recorded for engines '" + names[i].second + "' and '" +
             names[j].second + "'");
  }
  return failures;
}

// One production evidence store on the same registered-lane authority as
// admission. The full typed signature prevents an F32 generation (or another
// legacy entry point sharing a row) from attesting to any other cell.
namespace {
using EvidenceKey = std::tuple<std::string, std::string, std::string, DataType, DataType,
                               std::vector<DataType>, std::vector<DataType>, std::string>;
struct CentralEvidenceStore {
  std::mutex mutex;
  std::map<EvidenceKey, CentralLaneEvidence> records;
};
CentralEvidenceStore& centralEvidenceStore() {
  static CentralEvidenceStore store;
  return store;
}
bool observedEmission(const CentralLaneEvidence& evidence) {
  return (evidence.stages & (static_cast<uint8_t>(CentralLaneEvidenceStage::GENERATED) |
                            static_cast<uint8_t>(CentralLaneEvidenceStage::COMPILED) |
                            static_cast<uint8_t>(CentralLaneEvidenceStage::EXECUTED))) != 0;
}
// Thread-local, not process-wide: every report-internal probe this scope
// exists to silence (the coverage admission sweep, the reference-lane
// harness's runNative/evaluateLane, the eager delegation census) runs
// synchronously on the thread that called into the catalog report, so a
// depth counter on that one thread sees every nested probe call and a
// concurrent production emission/decline on any other thread keeps its own
// counter at zero and still publishes normally.
thread_local int g_kernelSpecCensusProbeDepth = 0;
}  // namespace

KernelSpecCensusProbeScope::KernelSpecCensusProbeScope() { ++g_kernelSpecCensusProbeDepth; }
KernelSpecCensusProbeScope::~KernelSpecCensusProbeScope() { --g_kernelSpecCensusProbeDepth; }
bool kernelSpecCensusProbeActive() { return g_kernelSpecCensusProbeDepth > 0; }

namespace {
// kernelSpecCensusAbsorbsDefect's count, per thread for the same reason as the depth above.
thread_local unsigned long long g_kernelSpecCensusAbsorbedDefects = 0;
}  // namespace

bool kernelSpecCensusAbsorbsDefect() {
  if (!kernelSpecCensusProbeActive()) return false;
  ++g_kernelSpecCensusAbsorbedDefects;
  return true;
}

unsigned long long kernelSpecCensusAbsorbedDefects() { return g_kernelSpecCensusAbsorbedDefects; }

const char* runtimeAdmissionClassName(RuntimeAdmissionClass value) {
  switch (value) {
    case RuntimeAdmissionClass::NOT_ASKED: return "NOT_ASKED";
    case RuntimeAdmissionClass::ADMITTED: return "ADMITTED";
    case RuntimeAdmissionClass::NATIVE_REGION: return "NATIVE_REGION";
    case RuntimeAdmissionClass::DECLINED: return "DECLINED";
  }
  return "NOT_ASKED";
}

RuntimeAdmissionClass runtimeAdmissionClassOfVerdict(LaneCoverageVerdict verdict) {
  if (verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION) return RuntimeAdmissionClass::ADMITTED;
  if (verdict == LaneCoverageVerdict::SUPPLY) return RuntimeAdmissionClass::NATIVE_REGION;
  return RuntimeAdmissionClass::DECLINED;
}

void recordCentralLaneEvidence(const std::string& engine, const RowDispatch& dispatch,
                               CentralLaneEvidenceStage stage, const std::string& artifact) {
  // The report's own admission/reference probing reaches this exact function
  // (see KernelLaneCoverage.h's KernelSpecCensusProbeScope doc comment) --
  // never real production compilation/execution. Checked first and cheaply,
  // before touching the dispatch or the store, so a probe never needs its
  // own suppression logic.
  if (kernelSpecCensusProbeActive()) return;
  if (engine.empty() || !dispatch.hasProgram() || (dispatch.row == nullptr && dispatch.programSpec == nullptr)) return;
  if ((stage == CentralLaneEvidenceStage::COMPILED || stage == CentralLaneEvidenceStage::EXECUTED) && artifact.empty())
    THROW_EXCEPTION("central lane evidence: successful compilation/execution requires an artifact identity");
  const uint8_t stageBit = static_cast<uint8_t>(stage);
  const bool legacySlot = dispatch.slot.legacyFamily != graph::LEGACY_NOT_SET && dispatch.slot.legacyOpNum >= 0;
  const void* rowPtr = dispatch.programSpec != nullptr ? static_cast<const void*>(dispatch.programSpec)
                                                       : static_cast<const void*>(dispatch.row);
  struct FastEvidenceKey {
    std::string engine;
    const void* rowPtr = nullptr;
    LongType opHash = 0;
    int legacyFamily = 0;
    int legacyOpNum = -1;
    DataType compute = DataType::UNKNOWN;
    std::vector<DataType> inputs;
    std::vector<DataType> outputs;
    std::string artifact;
    bool operator==(const FastEvidenceKey& o) const {
      return rowPtr == o.rowPtr && opHash == o.opHash && legacyFamily == o.legacyFamily &&
             legacyOpNum == o.legacyOpNum && compute == o.compute && engine == o.engine &&
             inputs == o.inputs && outputs == o.outputs && artifact == o.artifact;
    }
  };
  struct FastEvidenceKeyHash {
    size_t operator()(const FastEvidenceKey& k) const noexcept {
      size_t h = std::hash<const void*>{}(k.rowPtr);
      h ^= std::hash<LongType>{}(k.opHash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= static_cast<size_t>(k.legacyFamily * 31 + k.legacyOpNum) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= static_cast<size_t>(k.compute) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<std::string>{}(k.engine) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= std::hash<std::string>{}(k.artifact) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      for (DataType dt : k.inputs) h ^= static_cast<size_t>(dt) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      for (DataType dt : k.outputs) h ^= static_cast<size_t>(dt) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct EvidenceTls {
    std::unordered_map<FastEvidenceKey, uint8_t, FastEvidenceKeyHash> seen;
    FastEvidenceKey scratchKey;
  };
  thread_local EvidenceTls tlsEvidence;
  FastEvidenceKey& fastKey = tlsEvidence.scratchKey;
  fastKey.engine.assign(engine);
  fastKey.rowPtr = rowPtr;
  fastKey.opHash = legacySlot ? 0 : dispatch.slot.opHash;
  fastKey.legacyFamily = legacySlot ? dispatch.slot.legacyFamily : 0;
  fastKey.legacyOpNum = legacySlot ? dispatch.slot.legacyOpNum : -1;
  fastKey.compute = dispatch.compute;
  fastKey.artifact.assign(artifact);
  fastKey.inputs.clear();
  fastKey.inputs.reserve(dispatch.slot.inputs.size());
  for (const auto& input : dispatch.slot.inputs) fastKey.inputs.push_back(operandLiveType(input));
  fastKey.outputs.clear();
  fastKey.outputs.reserve(dispatch.slot.outputs.size());
  for (const auto& output : dispatch.slot.outputs) fastKey.outputs.push_back(operandLiveType(output));
  if (fastKey.inputs.empty() && fastKey.outputs.empty()) return;
  auto& tlsEvidenceSeen = tlsEvidence.seen;
  auto seenIt = tlsEvidenceSeen.find(fastKey);
  if (seenIt != tlsEvidenceSeen.end() && (seenIt->second & stageBit) == stageBit) {
    return;
  }
  RegisteredLaneTables tables;
  if (!findLaneTables(engine, tables)) return;
  CentralLaneEvidence evidence;
  evidence.engine = engine;
  evidence.row = (dispatch.programSpec != nullptr ? dispatch.programSpec : dispatch.row)->name;
  evidence.compute = dispatch.compute;
  evidence.artifact = artifact;
  // A legacy slot also carries its name's hash; it is identified by its
  // (family, opNum) tuple, never by a same-named registered declarable.
  if (!legacySlot && dispatch.slot.opHash != 0) {
    auto* op = ops::OpRegistrator::getInstance().getOperation(dispatch.slot.opHash);
    if (op != nullptr && op->getOpName() != nullptr)
      evidence.identity = nativeCoverageDeclarableKey(*op->getOpName());
  } else {
    const auto& index = nativeCoverageLegacyKeyIndex();
    const auto found = index.find({dispatch.slot.legacyFamily, dispatch.slot.legacyOpNum});
    if (found != index.end()) evidence.identity = found->second;
  }
  // An unresolved identity cannot be replaced by its row: aliases and fused
  // members are not a license to invent native denominator entries.
  if (evidence.identity.empty()) return;
  // The array's own dtype (operandLiveType): a storage view's `type` is the equal-width integer view it runs as
  // (viewAsStorageInteger), while the census cell the evidence is for is the native op's call at the array's dtype.
  evidence.inputs = fastKey.inputs;
  evidence.outputs = fastKey.outputs;
  evidence.dtype = evidence.inputs.empty() ? evidence.outputs[0] : evidence.inputs[0];
  evidence.stages = stageBit;
  EvidenceKey key{engine, evidence.identity, evidence.row, evidence.dtype, evidence.compute,
                  evidence.inputs, evidence.outputs, artifact};
  auto& store = centralEvidenceStore();
  {
    std::lock_guard<std::mutex> lock(store.mutex);
    auto found = store.records.find(key);
    if (found == store.records.end()) store.records.emplace(std::move(key), std::move(evidence));
    else found->second.stages |= evidence.stages;
  }
  if (seenIt != tlsEvidenceSeen.end()) {
    seenIt->second |= stageBit;
  } else {
    if (tlsEvidenceSeen.size() >= 2048u) tlsEvidenceSeen.clear();
    tlsEvidenceSeen.emplace(fastKey, stageBit);
  }
}

void recordCentralEmissionWitness(const std::string& engine, const RowDispatch& dispatch) {
  recordCentralLaneEvidence(engine, dispatch, CentralLaneEvidenceStage::GENERATED);
}

std::vector<CentralLaneEvidence> centralLaneEvidence() {
  auto& store = centralEvidenceStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  std::vector<CentralLaneEvidence> result;
  for (const auto& entry : store.records) result.push_back(entry.second);
  return result;
}

std::vector<std::pair<std::string, std::set<std::string>>> centralEmissionWitnesses() {
  std::map<std::string, std::set<std::string>> rows;
  for (const auto& evidence : centralLaneEvidence())
    if (observedEmission(evidence)) rows[evidence.engine].insert(evidence.row);
  return {rows.begin(), rows.end()};
}

std::string formatKernelLaneCoverageReport() { return formatKernelLaneCoverageReport(""); }

namespace {
// Whether a lane has a translation for a row at all, whatever one cell's dtype, call or device: the
// "ops possible" of a backend (COVERAGE_ROW's mapped=/unknown= counts). MAPPED: the lane admitted the
// cell, or declined it for a reason that leaves the row's translation in place (a dtype or type
// contract, a device or vendor-library limit, the working set, an emission defect, a policy).
// UNMAPPED: the lane has no translation (a rejected or unreachable primitive, no program, a region,
// template or API mapping it does not take) or hands the row to the native op. UNKNOWN: the cell
// never reached the lane's admission, or admission's cause is untyped.
enum class CellMapping : uint8_t { UNKNOWN, UNMAPPED, MAPPED };

// The typed RouteCause of an admission answer, never its text. Exhaustive: a new RouteCause must be
// placed here before the census compiles cleanly.
CellMapping cellMappingOf(RouteCause cause) {
  switch (cause) {
    case RouteCause::NONE:
    case RouteCause::PRIMITIVE_DEVICE:
    case RouteCause::PRIMITIVE_ADMISSION:
    case RouteCause::PRIMITIVE_DTYPE:
    case RouteCause::DTYPE_DOMAIN:
    case RouteCause::CENTRAL_COMPUTE_TYPE:
    case RouteCause::LANE_COMPUTE_TYPE:
    case RouteCause::LANE_TABLE_WIDEN:
    case RouteCause::LANE_TABLE_NARROW:
    case RouteCause::LANE_ROUNDING_HELD_WIDE:
    case RouteCause::CONVOLUTION_DTYPE:
    case RouteCause::EMISSION_DEFECT:
    case RouteCause::DEVICE_LIMIT:
    case RouteCause::LIBRARY_LIMIT:
    case RouteCause::WORKING_SET:
    case RouteCause::ROUTING_POLICY:
    case RouteCause::NUMERICS_PERMISSION:
    case RouteCause::PROFITABILITY:
    case RouteCause::COMPILE_SCOPE:
      return CellMapping::MAPPED;
    case RouteCause::SUPPLY_PRIMITIVE:
    case RouteCause::SUPPLY_PRECISION:
    case RouteCause::SUPPLY_ORDERED_PICK:
    case RouteCause::SUPPLY_CONVERSION:
    case RouteCause::SUPPLY_ASSOCIATION:
    case RouteCause::SUPPLY_WHOLE_CONTRACT:
    case RouteCause::PRIMITIVE_REJECTED:
    case RouteCause::PRIMITIVE_UNREACHABLE:
    case RouteCause::NO_PROGRAM:
    case RouteCause::CARRIED_REGION:
    case RouteCause::PROGRAM_TEMPLATE:
    case RouteCause::MAPPING:
      return CellMapping::UNMAPPED;
    case RouteCause::PRIMITIVE_NOT_WALKED:
    case RouteCause::PRIMITIVE_COMPOSED:
    case RouteCause::PROBE_MISSING:
    case RouteCause::PROBE_INVALID:
    case RouteCause::UNCLASSIFIED:
    case RouteCause::COUNT_:
      return CellMapping::UNKNOWN;
  }
  return CellMapping::UNKNOWN;
}

// The better-informed of two readings of one row on one lane: a translation on any device, call
// form or profile makes it MAPPED; otherwise a known absence beats an unknown.
CellMapping combineCellMapping(CellMapping a, CellMapping b) {
  if (a == CellMapping::MAPPED || b == CellMapping::MAPPED) return CellMapping::MAPPED;
  if (a == CellMapping::UNMAPPED || b == CellMapping::UNMAPPED) return CellMapping::UNMAPPED;
  return CellMapping::UNKNOWN;
}

const char* cellMappingName(CellMapping mapping) {
  switch (mapping) {
    case CellMapping::MAPPED: return "MAPPED";
    case CellMapping::UNMAPPED: return "UNMAPPED";
    case CellMapping::UNKNOWN: return "UNKNOWN";
  }
  return "UNKNOWN";
}

// A typed central-program walk, not a compiler invocation. In particular,
// suppliesType and individual primitive entries are never op implementations.
struct CentralProgramEvidence {
  bool observed = false;
  bool inconclusive = false;
  bool conflicting = false;
  std::string status;
  std::string reason;
  size_t dispatchProfiles = 0;
  // centralLaneCoverage's reading of its one profile; engineLaneCoverage and cachedEngineLaneCoverage
  // combine it over profiles and call forms (combineCellMapping). mergeCentralProgramEvidence never
  // touches it.
  CellMapping mapping = CellMapping::UNKNOWN;
};

void mergeCentralProgramEvidence(CentralProgramEvidence& aggregate, const CentralProgramEvidence& evidence) {
  aggregate.dispatchProfiles += evidence.dispatchProfiles;
  if (!evidence.observed || evidence.inconclusive || evidence.status == "UNKNOWN") {
    aggregate.inconclusive = true;
    if (aggregate.reason.empty()) aggregate.reason = evidence.reason.empty()
        ? "one or more central dispatch profiles had no classifiable result" : evidence.reason;
  }
  if (evidence.conflicting) {
    aggregate.conflicting = true;
    aggregate.reason = evidence.reason.empty()
        ? "central program status differs across registered lane/device profiles" : evidence.reason;
  }
  if (evidence.observed && evidence.status != "UNKNOWN") {
    if (!aggregate.observed) {
      aggregate.status = evidence.status;
      aggregate.observed = true;
    } else if (aggregate.status != evidence.status) {
      aggregate.conflicting = true;
      aggregate.reason = "central program status differs across registered lane/device profiles";
    }
  }
}

std::string centralProgramStatus(const CentralProgramEvidence& evidence) {
  if (!evidence.observed || evidence.inconclusive || evidence.conflicting) return "UNKNOWN";
  return evidence.status;
}

// Cause annotation on a CENTRAL_TYPED_ADMISSION cell: the lane admits the cell
// but its own default compile scope does not run it unless asked
// (LaneTableTraits::defaultCompileScope, declared by Triton from
// TritonCompileScope.h). "SCOPE_EXCLUDED:<KernelCategory>". Never a DECLINE
// cause: tools/coverage/op_coverage.py reports it as its own SCOPE_EXCLUDED
// status, admitted-capable and not executed by default policy.
constexpr const char* kScopeExcludedCausePrefix = "SCOPE_EXCLUDED:";

// The operand types of the sample a cell's probe bound: the slot descriptor centralLaneCoverage hands
// to dispatchSlot, whose output types are the native shape function's (describeRowSample), and for a
// cell a non-default call form won, that form's sample. `probed` is false when the cell was decided
// before any sample existed (no row, a dtype outside the row's mask, no device profile); its types
// are then empty, because no probe asked anything.
struct CoverageProbeTypes {
  bool probed = false;
  std::vector<DataType> inputs;
  std::vector<DataType> outputs;
};

// `types` in the export's short dtype vocabulary (kernelDTypeBitNames()'s "F32"/"I64"/..., the one
// every dtype column of the export uses), comma-separated. A type outside the KDT_* mask (F8, UTF8,
// ...) has no short code and keeps DataTypeUtils::asString's name.
std::string coverageProbeTypesText(const std::vector<DataType>& types) {
  std::string text;
  for (size_t k = 0; k < types.size(); ++k) {
    if (k > 0) text += ",";
    std::string name = DataTypeUtils::asString(types[k]);
    for (const auto& bit : kernelDTypeBitNames()) {
      if (kernelDTypeBitToDataType(bit.first) == types[k]) {
        name = bit.second;
        break;
      }
    }
    text += name;
  }
  return text;
}

// Why a lane neither lowers nor declines a row of a body-less plan-level category (ADR-0169 decision 2): the
// detail of that row's NATIVE_DEFERRED cells, stated from the category's own mechanism and never from the op's
// name. Such a row states only the op's identity (KernelSpec::validate rejects a program on one), so the text says
// where the op runs and what a lane's coverage of it is instead.
std::string nativeDeferredReason(const KernelSpec& row) {
  switch (row.category) {
    case KernelCategory::CONTROL:
      return row.name +
             " is a plan control op (ADR-0169 CONTROL): the plan runs it live on the host as control flow around "
             "the ops of its body; those ops are plan slots with rows and lane verdicts of their own, which is what "
             "a lane covers of it; the control flow itself is deferred, not by design, until the ADR-0184 control "
             "building blocks exist (RowGraph LOOP, a data-dependent trip count, a store at a computed index, a "
             "nested-plan call), and it has no kernel for the lane to lower or decline";
    case KernelCategory::LIST:
      return row.name +
             " is a list op (ADR-0169 LIST): the plan runs it on list slots (ADR-0152), the list handle being an "
             "operand, so it has no kernel for the lane to lower or decline";
    case KernelCategory::HOST_EFFECT:
      return row.name +
             " is a host effect (ADR-0169 HOST_EFFECT): its result is a host-side effect the plan performs "
             "(assert, print, seed state, checkpoint copy, executor callback), not a tensor transform, so it has no "
             "kernel for the lane to lower or decline";
    default:
      break;
  }
  throw std::runtime_error(row.name + ": " + kernelCategoryName(row.category) +
                           " is not a body-less plan-level category (nativeDeferredReason)");
}

// The checkpoint a lane-admission decline stopped at (CoverageCheckpoint), from typed facts only. A capability the
// verdict names is DEVICE; a routing-policy, numerics-permission, profitability or compile-scope cause is POLICY.
// Otherwise admitSlot's own order decides (RowDispatchTemplates.h): a slot no API mapping resolves is admitted
// through dispatchStages, and when that stage plan does not form the decline is STAGE_PLAN; every other decline
// (a mapped call's type binding, a stage's width, type binding or admission) is BACKEND_STAGE. Two orders admitSlot
// has that this reading does not: a routing rule that forbids the mapped route while a mapping resolves reads
// BACKEND_STAGE, and a quantized-storage decline on a slot whose stage plan also fails reads STAGE_PLAN.
CoverageCheckpoint laneAdmissionCheckpoint(const RegisteredLaneTables& lane, const RowDispatch& dispatch,
                                           const RouteVerdict& admission, bool deviceCapabilityLimited) {
  if (deviceCapabilityLimited) return CoverageCheckpoint::DEVICE;
  switch (admission.cause()) {
    case RouteCause::ROUTING_POLICY:
    case RouteCause::NUMERICS_PERMISSION:
    case RouteCause::PROFITABILITY:
    case RouteCause::COMPILE_SCOPE:
      return CoverageCheckpoint::POLICY;
    default:
      break;
  }
  ResolvedProgramCall call;
  std::string mappingRejection;
  if (lane.resolveMapping(lane.accessor, dispatch, call, mappingRejection)) return CoverageCheckpoint::BACKEND_STAGE;
  return dispatchStages(dispatch, lane.traits(lane.accessor)).ok() ? CoverageCheckpoint::BACKEND_STAGE
                                                                    : CoverageCheckpoint::STAGE_PLAN;
}

// The plan slot a census cell's call is (ADR-0201 Decision 7.9): the row's probe slot (buildKernelCoverageProbeSlot:
// its wiring, identity and op traits) carrying the cell's own identity and call arguments -- `sample`, the call
// dispatchSlot was asked with, call form included -- and then its argument-gated random state resolved from those
// arguments, as every slot producer resolves it (NativePlanCompiler.cpp, NativeDynamicShapePlan.cpp,
// EagerDispatch.cpp). It is the slot admitSlotMemberOnLane asks nativeSlotRegionRejection about, exactly as the
// planner asks it of its own.
void bindCensusCallSlot(const KernelSpec* spec, const SlotDescriptor& sample, bool legacyIdentity,
                        graph::NativeSlot& slot) {
  buildKernelCoverageProbeSlot(spec, slot);
  if (legacyIdentity) {
    // An alias's native entry point is its legacy tuple (the sample's identity): no wrapper is instantiated for it,
    // so the region check tests the constructor the region itself uses.
    slot.ident.opHash = 0;
    slot.ident.op = nullptr;
    slot.ident.opName = sample.opName;
    slot.legacy.legacyOpType = sample.legacyFamily;
    slot.legacy.legacyOpNum = sample.legacyOpNum;
  }
  graph::SlotArgs& args = slot.args;
  delete[] args.iArgs;
  args.iArgs = nullptr;
  args.numIArgs = 0;
  if (!sample.iArgs.empty()) {
    args.iArgs = new LongType[sample.iArgs.size()];
    std::copy(sample.iArgs.begin(), sample.iArgs.end(), args.iArgs);
    args.numIArgs = static_cast<int>(sample.iArgs.size());
  }
  delete[] args.tArgs;
  args.tArgs = nullptr;
  args.numTArgs = 0;
  if (!sample.tArgs.empty()) {
    args.tArgs = new double[sample.tArgs.size()];
    std::copy(sample.tArgs.begin(), sample.tArgs.end(), args.tArgs);
    args.numTArgs = static_cast<int>(sample.tArgs.size());
  }
  delete[] args.bArgs;
  args.bArgs = nullptr;
  args.numBArgs = 0;
  if (!sample.bArgs.empty()) {
    args.bArgs = new bool[sample.bArgs.size()];
    for (size_t i = 0; i < sample.bArgs.size(); ++i) args.bArgs[i] = sample.bArgs[i] != 0;
    args.numBArgs = static_cast<int>(sample.bArgs.size());
  }
  delete[] args.dArgs;
  args.dArgs = nullptr;
  args.numDArgs = 0;
  if (!sample.dArgs.empty()) {
    args.dArgs = new DataType[sample.dArgs.size()];
    std::copy(sample.dArgs.begin(), sample.dArgs.end(), args.dArgs);
    args.numDArgs = static_cast<int>(sample.dArgs.size());
  }
  delete[] args.sArgs;
  args.sArgs = nullptr;
  args.numSArgs = 0;
  if (!sample.sArgs.empty()) {
    args.sArgs = new std::string[sample.sArgs.size()];
    std::copy(sample.sArgs.begin(), sample.sArgs.end(), args.sArgs);
    args.numSArgs = static_cast<int>(sample.sArgs.size());
  }
  slot.resolveArgumentGatedRandomState();
}

LaneCoverageRow centralLaneCoverage(const RegisteredLaneTables& lane, const KernelSpec* spec,
                                    DataType dtype, const std::string& dtypeName,
                                    const DeviceProfile& device, const std::string& deviceReason,
                                    std::map<std::pair<std::string, DataType>, SlotDescriptor>& samples,
                                    bool& production, CentralProgramEvidence& centralProgram,
                                    const NativeCoverageIdentity* identity = nullptr,
                                    CoverageProbeTypes* probe = nullptr) {
  LaneCoverageRow cell;
  centralProgram.observed = true;
  centralProgram.dispatchProfiles = 1;
  cell.rowName = spec == nullptr ? "-" : spec->name;
  cell.dtypeName = dtypeName;
  production = false;
  if (spec == nullptr) {
    centralProgram.status = "NO_ROW";
    centralProgram.reason = "native identity has no registered KernelSpec row";
    centralProgram.mapping = CellMapping::UNMAPPED;
    cell.cause = cell.reason = "NO_ROW";
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  if (dtype == DataType::UNKNOWN) {
    centralProgram.inconclusive = true;
    centralProgram.reason = "native descriptor has no concrete dtype for central dispatch";
    cell.cause = "PROBE_MISSING:DTYPE_BINDING";
    cell.reason = cell.cause + " declared dtype has no DataType binding";
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  bool declaredType = false;
  const uint32_t admitted = effectiveKernelSpecDtypes(spec);
  for (const auto& bit : kernelDTypeBitNames())
    if (kernelDTypeBitToDataType(bit.first) == dtype && (admitted & bit.first) != 0) declaredType = true;
  if (!declaredType) {
    centralProgram.inconclusive = true;
    centralProgram.reason = "native descriptor dtype is outside the KernelSpec row dtype mask";
    cell.cause = cell.reason = "ROW_DTYPE_MASK";
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  if (!deviceReason.empty()) {
    centralProgram.inconclusive = true;
    centralProgram.reason = deviceReason;
    cell.cause = "PROBE_MISSING:DEVICE_PROFILE";
    cell.reason = deviceReason;
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  // A legacy BROADCAST alias onto an IDENTITY row (BROADCAST CopyPws ->
  // assign) is called with its forwarded operand broadcast into the output
  // ([1, cols] into [rows, cols], NativeBroadcastOp's form). The IDENTITY row
  // states no alignment of its own, so its default sample is the same-shape
  // copy; probe the alias's own call form instead, the invocation the plan
  // dispatches. A binary row's alias already probes its own alignment.
  const bool legacyBroadcastIdentity =
      identity != nullptr && identity->legacy && spec->category == KernelCategory::IDENTITY &&
      (identity->familyCode == graph::LEGACY_BROADCAST || identity->familyCode == graph::LEGACY_BROADCAST_BOOL ||
       identity->familyCode == graph::LEGACY_BROADCAST_INT);
  // A legacy identity may resolve to a legacyPlaced copy of `spec` whose alignments differ from the declarable row of
  // the same `spec->name` (e.g. LEGACY_BROADCAST's AXIS_TAD vs declarable binary broadcast). Keep legacy samples
  // separated by family code so a prior declarable row sweep never poisons a legacy identity's sample.
  const std::string sampleName = legacyBroadcastIdentity
                                     ? spec->name + "#legacy_broadcast"
                                     : (identity != nullptr && identity->legacy)
                                           ? spec->name + "#legacy_" + std::to_string(identity->familyCode)
                                           : spec->name;
  const auto key = std::make_pair(sampleName, dtype);
  auto found = samples.find(key);
  if (found == samples.end()) {
    // No lane logic belongs in sample construction; every lane consumes the
    // same centrally described operand types, shapes, defaults and literals.
    if (legacyBroadcastIdentity) {
      ProbeExtents extents;
      extents.broadcastAxis = 0;
      extents.name = "legacy_broadcast";
      found = samples.emplace(key, describeRowSample(*spec, dtype, device, extents)).first;
    } else {
      found = samples.emplace(key, describeRowSample(*spec, dtype, device)).first;
    }
  }
  SlotDescriptor sample = found->second;
  sample.device = device;
  // Every device of an engine probes this one sample (it is described once per (row, dtype), and a
  // device only sets `sample.device`), so the first device to reach it records the probe's types.
  if (probe != nullptr && !probe->probed) {
    probe->probed = true;
    for (const SlotOperand& operand : sample.inputs) probe->inputs.push_back(operand.type);
    for (const SlotOperand& operand : sample.outputs) probe->outputs.push_back(operand.type);
  }
  if (!sample.rejection.empty()) {
    centralProgram.inconclusive = true;
    centralProgram.reason = "central dispatch sample is invalid: " + sample.rejection;
    // A synthetic sample failure is not evidence of missing implementation.
    cell.verdict = LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED;
    cell.cause = "DEVICE_BUILD_UNVERIFIED:" + spec->name;
    cell.reason = "PROBE_INVALID:SAMPLE " + sample.rejection;
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  // ADR-0169 decision 2: a CONTROL / LIST / HOST_EFFECT row is the op's identity only -- never a program
  // (KernelSpec::validate rejects one that carries one) -- so there is nothing for this lane to lower and nothing
  // to decline: the plan runs the op. Every lane reports such a row NATIVE_DEFERRED (cause NATIVE_DEFERRED:<row>,
  // the category's mechanism as the detail) instead of the CENTRAL_NO_PROGRAM decline of a row that merely lacks a
  // program. Decided after the sample above, so the cell carries the operand types of the call native accepts and a
  // row whose declared arity or dtypes native's shape function refuses still reports the invalid sample, and before
  // dispatch, which has no program to resolve.
  if (isNativeDeferredCategory(spec->category)) {
    centralProgram.status = "NO_SHARED_PROGRAM";
    centralProgram.reason = nativeDeferredReason(*spec);
    centralProgram.mapping = CellMapping::UNMAPPED;
    cell.verdict = LaneCoverageVerdict::NATIVE_DEFERRED;
    cell.reason = centralProgram.reason;
    cell.cause = classifyLaneCoverageCause(spec, cell.verdict, cell.reason);
    cell.checkpoint = CoverageCheckpoint::NATIVE_DEFERRED;
    return cell;
  }
  if (identity != nullptr && identity->legacy) {
    // An alias's native entry point is its tuple, not the canonical hash.
    sample.opHash = 0;
    sample.legacyFamily = identity->familyCode;
    sample.legacyOpNum = identity->opNumber;
    sample.opName = identity->primary;
  }
  // The runtime ask is central dispatch then member admission, as the planner's (dispatchLaneSlot, admitMemberOnLane):
  // a defect either absorbs inside the probe scope marks the cell (runtimeThrew).
  const unsigned long long absorbedBefore = kernelSpecCensusAbsorbedDefects();
  const RowDispatch dispatch = dispatchSlot(sample);
  if (dispatch.hasProgram() && dispatch.row == spec && dispatch.programSpec == spec) {
    centralProgram.status = "SHARED_PROGRAM";
    centralProgram.reason = "dispatchSlot(sample).hasProgram() before registered-lane admission";
  } else if (!dispatch.hasProgram() && dispatch.row == spec && dispatch.kind == RowProgramKind::NATIVE &&
             dispatch.nativeReason == spec->name + ": the row declares no primitive program") {
    centralProgram.status = "NO_SHARED_PROGRAM";
    centralProgram.reason = dispatch.nativeReason;
  } else {
    centralProgram.inconclusive = true;
    centralProgram.reason = dispatch.nativeReason.empty()
        ? "central dispatch did not resolve the native identity to its registered KernelSpec row"
        : dispatch.nativeReason;
  }
  if (!dispatch.hasProgram()) {
    cell.reason = dispatch.nativeReason.empty() ? "the central row has no primitive program" : dispatch.nativeReason;
    cell.cause = "CENTRAL_NO_PROGRAM";
    centralProgram.mapping = cellMappingOf(RouteCause::NO_PROGRAM);
    // A describer that declined the slot names its family (RowDispatch::declinedFamily): the op's own contract
    // refused this call. Otherwise central dispatch found no program for the slot.
    cell.routeCause = RouteCause::NO_PROGRAM;
    if (dispatch.declinedFamily != RowProgramKind::NATIVE) {
      cell.checkpoint = CoverageCheckpoint::OP_CONTRACT;
      cell.declinedFamily = rowProgramKindName(dispatch.declinedFamily);
    } else {
      cell.checkpoint = CoverageCheckpoint::ROW_DISPATCH;
    }
    // Central dispatch is the runtime's first step too (dispatchLaneSlot): a slot with no program is declined there.
    cell.runtimeClass = RuntimeAdmissionClass::DECLINED;
    cell.runtimeThrew = kernelSpecCensusAbsorbedDefects() != absorbedBefore;
    return cell;
  }
  // The runtime's own member admission (ADR-0200 WU-0.3, ADR-0201 Decision 7.9): graph::admitSlotMemberOnLane is the
  // call the segment planner makes for every slot (RowDispatchBackend.cpp, NativeDynamicShapePlan_segments.cpp) --
  // admitMemberOnLane, whose native-region rule (nativeRegionAdmission) a range's members are admitted by too, then
  // whether a native region can be built for the slot (nativeSlotRegionRejection) -- asked here of the cell's own call
  // slot (bindCensusCallSlot). The census books its answer and decides nothing of its own: a member admitted as a
  // native region is SUPPLY -- a route planned before start, never a fallback after a throw -- an admitted program is
  // CENTRAL_TYPED_ADMISSION, every other answer is the decline it names. A native region on a device without the
  // type's capability is that region (K3): the native op runs on host memory, and the vendor table keeps the device's
  // limit out of its admissions. The one census-only outcome is a defect production would have thrown, absorbed
  // inside the probe scope (kernelSpecCensusAbsorbsDefect): the cell is the decline the absorbing frame returned, and
  // runtimeThrew marks it.
  graph::NativeSlot callSlot;
  bindCensusCallSlot(spec, sample, identity != nullptr && identity->legacy, callSlot);
  bool nativeRegion = false;
  std::string supplied;
  ResolvedProgramCall mapped;
  bool viaMapping = false;
  // The runtime's typed answer; cell.reason is its text for the report.
  RouteVerdict admission;
  {
    AdmissionDeviceScope scope(device);
    admission = graph::admitSlotMemberOnLane(lane, dispatch, callSlot, &nativeRegion, &supplied);
    cell.reason = admission.text();
    cell.routeCause = admission.cause();
    // Which route the admitted program takes (LaneKind.h): a resolved
    // ProgramApiMapping (DELEGATE / TRANSLATE) for the region, or the lane's
    // own token tables.
    std::string mappingRejection;
    if (admission.empty() && !nativeRegion && lane.resolveMapping != nullptr)
      viaMapping = lane.resolveMapping(lane.accessor, dispatch, mapped, mappingRejection);
  }
  cell.runtimeClass = nativeRegion        ? RuntimeAdmissionClass::NATIVE_REGION
                      : admission.empty() ? RuntimeAdmissionClass::ADMITTED
                                          : RuntimeAdmissionClass::DECLINED;
  cell.runtimeThrew = kernelSpecCensusAbsorbedDefects() != absorbedBefore;
  if (nativeRegion) {
    // The lane hands the row to the native op: it has no translation of its own.
    centralProgram.mapping = CellMapping::UNMAPPED;
    cell.verdict = LaneCoverageVerdict::SUPPLY;
    cell.route = LaneRouteClass::NATIVE_SUPPLY;
    cell.cause = "NATIVE_SLOT:" + spec->name;
    cell.checkpoint = CoverageCheckpoint::LANE_SUPPLY;
    // The runtime's native-region answer: the SUPPLY half of typedProbeVerified's contract (KernelLaneCoverage.h).
    cell.typedProbeVerified = true;
    production = true;  // the registered native-region route, not central emission
    cell.reason = std::string("the lane's ") + lane.traits(lane.accessor).nativeRegions +
                  " runs the native op for supplied " + supplied;
    return cell;
  }
  if (!admission.empty()) {
    // The verdict names the capability its producer found missing
    // (deviceTypeRejection's DEVICE_LIMIT, a table primitive's own
    // PRIMITIVE_DEVICE requirement), whichever capability that is.
    const bool deviceCapabilityLimited =
        admission.hasCapability() &&
        (admission.cause() == RouteCause::DEVICE_LIMIT || admission.cause() == RouteCause::PRIMITIVE_DEVICE);
    {
      AdmissionDeviceScope scope(device);
      cell.checkpoint = laneAdmissionCheckpoint(lane, dispatch, admission, deviceCapabilityLimited);
    }
    // A decline with no typed cause is prose (RouteCause::NONE on a non-empty text): UNKNOWN.
    centralProgram.mapping =
        admission.cause() == RouteCause::NONE ? CellMapping::UNKNOWN : cellMappingOf(admission.cause());
    cell.cause = classifyLaneCoverageCause(spec, cell.verdict, cell.reason);
    // A table rejection is distinct from failure to construct a central program.
    // Derived composite rejections identify the unreachable primitive, not the
    // composite whose math is already declared by the shared ExprGraph.
    std::string rejected = extractTokenAfter(cell.reason, " rejects ");
    if (!rejected.empty()) {
      const std::string reached = extractTokenAfter(cell.reason, " into ");
      if (cell.reason.find(", which it rejects") != std::string::npos && !reached.empty()) rejected = reached;
      cell.cause = "LANE_REJECT:" + rejected;
    }
    // A named vendor constraint has its own token, distinct from malformed
    // programs and missing lowering/binding implementations. The lane states
    // the constraint's name on its verdict (RouteVerdict::libraryLimit); the
    // census reads it there and matches no wording.
    // So does a missing device capability. Every producer of those two
    // causes is typed, so the verdict decides them. For every other cause the
    // wording above still decides, and each cell where the verdict's own
    // fields would name a different cause is recorded for the catalog report
    // (ROUTE_VERDICT_TEXT_FALLBACK): the list of producers left to type
    // before this function reads no wording at all.
    const std::string typedCause = typedLaneCoverageCause(*spec, admission);
    if (deviceCapabilityLimited || (admission.cause() == RouteCause::LIBRARY_LIMIT && !admission.token().empty()))
      cell.cause = typedCause;
    else if (typedCause != cell.cause) {
      // Recorded without the row's own name, so the list is one line per
      // (lane, cause pair), not one per row.
      const auto withoutRow = [&](const std::string& cause) {
        const std::string suffix = ":" + spec->name;
        const bool named = cause.size() > suffix.size() &&
                           cause.compare(cause.size() - suffix.size(), suffix.size(), suffix) == 0;
        return named ? cause.substr(0, cause.size() - suffix.size()) : cause;
      };
      recordRouteVerdictTextFallback(
          lane.engine.c_str(),
          "census cause " + withoutRow(cell.cause) + " where the verdict names " + withoutRow(typedCause), admission);
    }
    return cell;
  }
  production = true;
  // Admission is NOT emission (the census-honesty contract): the lane's
  // declarative tables proved the program translates, which is exactly what
  // LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION records here. The actual
  // emission evidence is the central emission path's own witness
  // (recordCentralEmissionWitness, from logGenerated), reported separately in
  // COVERAGE_LANE_TOTALS -- never folded into this verdict. Native SUPPLY and
  // DECLINE stay the separate counted outcomes above.
  cell.verdict = LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION;
  cell.checkpoint = CoverageCheckpoint::ADMITTED;
  centralProgram.mapping = CellMapping::MAPPED;
  cell.typedProbeVerified = true;  // exact typed table walk, NOT a compiler probe
  cell.route = !viaMapping ? LaneRouteClass::TRANSLATED
               : mapped.route == ProgramRoute::DELEGATE ? LaneRouteClass::DELEGATED
                                                        : LaneRouteClass::MAPPED_TRANSLATE;
  // Capability ("can compile") has just admitted this cell. A lane's separate
  // "should compile" bit (ADR-0136 C.7: Triton's graph/gpu/TritonCompileScope.h,
  // the same predicate its production planner consults per slot) is reported as
  // a cause ANNOTATION on the admitted cell: the verdict, route, production and
  // typedProbeVerified above are untouched, so a lane test that forces the lane
  // (LaneUnderTest.TRITON: tritonCompileAll=true) still sees every
  // capability-admitted cell as executable. The policy is the lane's own
  // declaration in its registered tables (LaneTableTraits::defaultCompileScope),
  // read here exactly as nativeRegions above is -- a lane that declares none has
  // every admitted row in scope, and no engine name is consulted. It answers for
  // what the lane compiles when nothing was asked for, not the process's live
  // configuration, so the report is deterministic and the memoized cell cache
  // stays valid.
  const DefaultCompileScope defaultScope = lane.traits(lane.accessor).defaultCompileScope;
  if (defaultScope != nullptr && !defaultScope(spec).empty())
    cell.cause = std::string(kScopeExcludedCausePrefix) + kernelCategoryName(spec->category);
  return cell;
}

// Whether `row` reads an operand as one value, its element 0 whatever its length: a FIRST_ELEMENT operand or a
// scalar-bound input wired as a tensor (KernelExprEmitter.cpp's firstElement read).
bool kernelCoverageHasOneValueOperands(const KernelSpec& row) {
  return !row.scalarBoundInputs.empty() ||
         std::find(row.alignments.begin(), row.alignments.end(), KernelOperandAlignment::FIRST_ELEMENT) !=
             row.alignments.end();
}


// Current process RSS in bytes (/proc/self/statm on Linux), -1 when the
// platform reports none. Only read while DSP_DIAG(MEMORY) is enabled.
long long coverageRssBytes() {
  memory::MemoryReport report;
  return memory::MemoryUtils::retrieveMemoryStatistics(report) ? static_cast<long long>(report.getRSS()) : -1;
}

// A cell whose admission walk (and the emission probes it drives) grows RSS by
// at least this much is attributed by name under DSP_DIAG(MEMORY).
constexpr long long kCoverageCellRssReportBytes = 1LL << 20;

// RSS attribution for one coverage cell: (sweep, lane, row/identity, dtype).
// Inactive (no /proc read) unless DSP_DIAG(MEMORY) is enabled. The cell is
// announced on entry as well as on a large exit: a cell whose admission or
// emission probe never returns (runaway growth up to an OOM kill) has no exit
// line, so the last "cell begin" line is the only attribution such a run leaves.
class CoverageCellRssScope {
 public:
  CoverageCellRssScope(const char* sweep, const std::string& lane, const std::string& name, const std::string& dtype)
      : sweep_(sweep), lane_(lane), name_(name), dtype_(dtype), before_(DSP_DIAG_ENABLED(MEMORY) ? coverageRssBytes() : -1) {
    if (before_ >= 0)
      DSP_DIAG(MEMORY, "catalog probe cell begin: sweep=%s lane=%s name=%s dtype=%s rssBytes=%lld", sweep_,
               lane_.c_str(), name_.c_str(), dtype_.c_str(), before_);
  }
  ~CoverageCellRssScope() {
    if (before_ < 0) return;
    const long long after = coverageRssBytes();
    if (after < 0 || after - before_ < kCoverageCellRssReportBytes) return;
    DSP_DIAG(MEMORY, "catalog probe cell: sweep=%s lane=%s name=%s dtype=%s rssDelta=%lld rssBytes=%lld", sweep_,
             lane_.c_str(), name_.c_str(), dtype_.c_str(), after - before_, after);
  }
  CoverageCellRssScope(const CoverageCellRssScope&) = delete;
  CoverageCellRssScope& operator=(const CoverageCellRssScope&) = delete;

 private:
  const char* sweep_;
  const std::string& lane_;
  const std::string& name_;
  const std::string& dtype_;
  long long before_;
};

// A token with no whitespace for the report's space-separated columns.
std::string coverageToken(const std::string& value) {
  std::string token = value.empty() ? std::string("-") : value;
  for (char& c : token)
    if (std::isspace(static_cast<unsigned char>(c))) c = '_';
  return token;
}

// One profile's EMISSION_DEFECT decline inside an engine cell: the lane's typed admission took the call on `device`
// and its emission probe then failed there (classifyLaneCoverageCause's "EMISSION_DEFECT:<row>"). The engine cell's
// verdict is the best rank over its profiles, which is right for admission and wrong for defect accounting: a defect
// on one profile is hidden whenever another profile admits. crossCheckEmissionDefects therefore counts these, one per
// (cell, profile, call form). `callForm` names the call when it is not the cell's default call. Compact on purpose:
// the census retains whole cell sets (kRetainedCoverageFingerprints, INC-94c781955018), so a lane with a broad defect
// keeps three strings per defect, never a copy of the profile's full LaneCoverageRow.
struct ProfileEmissionDefect {
  std::string device;  // coverageToken(deviceId), the COVERAGE_PROFILE line's device field
  std::string callForm;
  std::string reason;  // the profile's own LaneCoverageRow::reason
};

constexpr const char* kEmissionDefectCausePrefix = "EMISSION_DEFECT:";

bool isEmissionDefectDecline(const LaneCoverageRow& row) {
  return row.verdict == LaneCoverageVerdict::DECLINE &&
         row.cause.compare(0, std::strlen(kEmissionDefectCausePrefix), kEmissionDefectCausePrefix) == 0;
}

// One engine's cell over every coverage device profile of that engine
// (coverageDeviceProfiles: the canonical sample devices plus every device a
// backend registered). The engine's cell EMITs when the central dispatch
// admits on at least one of its profiles; otherwise it carries a native supply
// when a profile has one, else the decline of a registered device, else the
// first sample's. `perProfile`, when given, receives one
// "COVERAGE_PROFILE <engine> <deviceId> <row> <dtype> <VERDICT> [<cause> <reason>]"
// line per profile. `probe`, when given, receives the operand types of the sample the profiles probed.
// `profileDefects`, when given, receives every profile whose own cell is an EMISSION_DEFECT decline.
LaneCoverageRow engineLaneCoverage(const RegisteredLaneTables& lane, const std::vector<DeviceProfile>& profiles,
                                   const KernelSpec* spec, DataType dtype, const std::string& dtypeName,
                                   std::map<std::pair<std::string, DataType>, SlotDescriptor>& samples,
                                   bool& production, const NativeCoverageIdentity* identity,
                                   std::ostringstream* perProfile,
                                   CentralProgramEvidence& centralProgram,
                                   CoverageProbeTypes* probe = nullptr,
                                   std::vector<ProfileEmissionDefect>* profileDefects = nullptr) {
  production = false;
  if (profiles.empty()) {
    LaneCoverageRow cell;
    centralProgram.inconclusive = true;
    centralProgram.reason = "no registered lane/device profile performed central dispatch";
    cell.rowName = spec == nullptr ? "-" : spec->name;
    cell.dtypeName = dtypeName;
    cell.cause = "PROBE_MISSING:DEVICE_PROFILE";
    cell.reason = cell.cause + " no coverage device profile is defined or registered for " + lane.engine;
    cell.checkpoint = CoverageCheckpoint::PROBE;
    return cell;
  }
  // A device a backend registered in this process is the one a call here runs
  // on; a canonical sample stands for hardware this process does not have. When
  // no profile takes the cell, the registered device's decline is the engine's
  // reason: reporting the first sample's instead named a limit of other hardware
  // (mlx:apple-m "lacks FP64") for 99 MLX cells whose registered device
  // (mlx:CPU:0, which holds DOUBLE) declines them for the row's own template.
  std::vector<std::string> registeredKeys;
  for (const DeviceProfile& registered : registeredDeviceProfiles(lane.engine))
    registeredKeys.push_back(registered.profileKey());
  // Central typed admission, then native supply, then a decline on a registered
  // device, then a decline on a sample; the first profile of the best rank.
  const auto rankOf = [&registeredKeys](const LaneCoverageRow& cell, const DeviceProfile& device) {
    if (cell.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION) return 3;
    if (cell.verdict == LaneCoverageVerdict::SUPPLY) return 2;
    const std::string key = device.profileKey();
    return std::find(registeredKeys.begin(), registeredKeys.end(), key) != registeredKeys.end() ? 1 : 0;
  };
  LaneCoverageRow first;
  bool haveFirst = false;
  int firstRank = -1;
  CentralProgramEvidence profileEvidence;
  CellMapping mapping = CellMapping::UNKNOWN;  // over every profile: a translation on any device counts
  for (const DeviceProfile& device : profiles) {
    bool admitted = false;
    CentralProgramEvidence currentProgram;
    const LaneCoverageRow cell =
        centralLaneCoverage(lane, spec, dtype, dtypeName, device, "", samples, admitted, currentProgram, identity,
                            probe);
    mergeCentralProgramEvidence(profileEvidence, currentProgram);
    mapping = combineCellMapping(mapping, currentProgram.mapping);
    if (perProfile != nullptr) {
      *perProfile << "COVERAGE_PROFILE " << lane.engine << " " << coverageToken(device.deviceId) << " "
                  << cell.rowName << " " << cell.dtypeName << " " << laneCoverageVerdictName(cell.verdict);
      if (cell.verdict != LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION)
        *perProfile << " " << (cell.cause.empty() ? "UNSPECIFIED" : cell.cause) << " " << cell.reason;
      *perProfile << "\n";
    }
    if (profileDefects != nullptr && isEmissionDefectDecline(cell))
      profileDefects->push_back(ProfileEmissionDefect{coverageToken(device.deviceId), std::string(), cell.reason});
    // A native route on one device cannot hide a central program on another
    // profile, and neither is observed emission.
    const int rank = rankOf(cell, device);
    if (!haveFirst || rank > firstRank) {
      first = cell;
      firstRank = rank;
      production = admitted;
      haveFirst = true;
    }
  }
  centralProgram = profileEvidence;
  centralProgram.mapping = mapping;
  return first;
}

// One engine cell of the admission sweep: engineLaneCoverage's result plus its
// COVERAGE_PROFILE lines. Every cell records them: the cache key does not say
// who asked, so a cell computed for a caller that renders no profile lines
// (the emission-defect cross-check runs before the report) is the cell the
// report is served afterwards.
// What the one-value conjunction (cachedEngineLaneCoverage) did for a cell's own call (CachedCoverageCell::oneValueWhole,
// COVERAGE_ONE_VALUE_WHOLE): NONE when the row reads no operand as one value or its whole form is its rank-0 form;
// PROBED when the whole form was swept on the lane; NATIVE_REFUSED when native refused the whole form (no call of the
// cell); UNBUILT when building the whole form threw.
enum class OneValueWholeProbe : uint8_t { NONE, PROBED, NATIVE_REFUSED, UNBUILT };
// The text a cell's reason carries when its whole one-value form decided it (cachedEngineLaneCoverage). The
// COVERAGE_ONE_VALUE_WHOLE dropped= tally reads a cell's final reason for exactly this text.
constexpr const char* kOneValueWholeDropped = " (one-value operands probed whole";

struct CachedCoverageCell {
  LaneCoverageRow row;
  bool production = false;
  std::string perProfile;
  CentralProgramEvidence centralProgram;
  // The call form (a KernelSpec iArgDefaults variant: callFormsOf) whose verdict `row` is, or "" when
  // `row` is the row's default call form. When a form won, `defaultForm` is the default form's own cell,
  // so a comparison against "the cell of the default call" (admitOnEveryLane) still reads that cell.
  std::string callForm;
  // That form's iArgs (the iArgDefaults its admitted sample was built from): the call a caller must
  // issue to run this cell (COVERAGE_CALL_FORM, below). Empty when `callForm` is, and for a form of a
  // row that declares no iArgs.
  std::vector<IArgParamSpec> callFormIArgs;
  // The DArgs that call passes: a free-dArg output key's D_ARG(0) (COVERAGE_CALL_FORM_DARGS). Empty for
  // a call that passes the DArgs its row's sample states.
  std::vector<DataType> callFormDArgs;
  LaneCoverageRow defaultForm;
  // The operand types of the sample that decided `row` (the winning call form's when `callForm` is
  // set), which the export writes as the cell's probeInputTypes / probeOutputTypes.
  CoverageProbeTypes probe;
  // The one-value conjunction's outcome for this cell's own call. A RowGraph call's whole-form probe is its own cell's
  // (the "<row>@<selector>" cell forEachSweptCell visits), never this one's.
  OneValueWholeProbe oneValueWhole = OneValueWholeProbe::NONE;
  // Every per-profile EMISSION_DEFECT of every call this cell evaluated: the default call, each call form native
  // accepts, and the one-value whole form. Independent of which profile or form decided `row`.
  std::vector<ProfileEmissionDefect> profileDefects;
};

// The admission sweep (both the row sweep and the native identity sweep) is a
// pure function of the registered KernelSpec rows, the registered lane tables
// and each engine's coverage device profiles: it walks typed tables and the
// EmissionProbe cache, never a compiler, device or execution. Every catalog
// report used to re-walk every (engine, row/identity, dtype, profile) cell,
// so each kernelSpecCatalogReport() call in one process repeated the whole
// sweep (KernelSpecCatalogConsistencyTest calls it about a dozen times). The
// cells are kept here once per process and rebuilt only when the fingerprint
// of those inputs changes (a row registered later, a backend registering a
// device profile). Runtime evidence (centralLaneEvidence: COVERAGE_OBSERVED,
// emitted/built/executed/cached) is NOT part of a cell and is re-read on
// every report, so a report after a production execution still states it.
//
// Cells are kept per fingerprint, never cleared on a change (DispatchEpoch.h:
// "returning an input to an earlier value legitimately finds the artifacts
// computed under that value again"): setting a routing rule and clearing it
// again serves the original cells instead of a second full sweep. The current
// and the previously selected fingerprint are kept (a set/clear round trip);
// an older one is dropped, so the census holds at most two cell sets (the
// full catalog gate's memory bound, INC-94c781955018).
constexpr size_t kRetainedCoverageFingerprints = 2;

struct CoverageCellCache {
  std::mutex mutex;
  std::string fingerprint;  // the fingerprint the current sweep reads and fills
  std::map<std::string, std::map<std::string, CachedCoverageCell>> cellsByFingerprint;
  std::deque<std::string> recency;  // least recently selected first
};

CoverageCellCache& coverageCellCache() {
  static CoverageCellCache cache;
  return cache;
}

}  // namespace

// Constructs every graph backend this artifact catalogs (graph::graphBackendCatalogEntries(),
// explicit-priority-only rows included) before a census reads device profiles. Triton CPU,
// MLIR CPU JIT, the CUDA JIT lanes, Hexagon and NNAPI register their live DeviceProfile only in
// their constructors, so a census taken before the first plan answered for the canonical samples
// alone and every later one for the live device too: a different coverageSweepFingerprint for
// the same process state (measured: KernelLaneCoverageTest's third full sweep, which also evicted
// the first sweep's cells). OpenVINO, oneDNN Graph and ACL register at load for the same reason.
// Construction is idempotent (singletons); a plan constructs the same rows on its first resolve.
void ensureCatalogBackendProfilesRegistered() {
  for (const graph::GraphBackendCatalogEntry& entry : graph::graphBackendCatalogEntries()) (void)entry.instance();
}

namespace {

// The static inputs the admission sweep reads: the KernelSpec row count, per
// registered engine its name and every coverage profile's serialized capability
// contract (DeviceProfile::profileKey), and ADR-0168's dispatch epoch. The
// epoch covers every mid-process input the admission predicates themselves read
// (the routing policy's three levels' rule text, the numerics permissions, the
// helper enable/disable switches, Triton's compile scope), so a change to any
// of them rebuilds the cells instead of serving cells whose admits/declines
// answer a policy that no longer exists.
std::string coverageSweepFingerprint(const std::vector<RegisteredLaneTables>& registry,
                                     const std::map<std::string, std::vector<DeviceProfile>>& profiles) {
  std::ostringstream key;
  key << "rows=" << KernelSpecRegistry::getInstance().all().size();
  for (const auto& entry : registry) {
    key << "\nengine=" << entry.engine;
    const auto found = profiles.find(entry.engine);
    if (found == profiles.end()) continue;
    for (const DeviceProfile& device : found->second) key << "\nprofile=" << device.profileKey();
  }
  key << "\ndispatch=" << std::hex << config::DispatchEpoch::getInstance().fingerprint() << std::dec;
  return key.str();
}

// A coverage fingerprint (a multi-line key) as 16 hex digits for a one-line diagnostic.
std::string dispatchValueHashHex(const std::string& text) {
  std::ostringstream hex;
  hex << std::hex << config::dispatchValueHash(text);
  return hex.str();
}

// Selects the cell set of the sweep's current static inputs: an existing set
// when those inputs were seen before, an empty one otherwise (evicting the
// least recently selected set beyond kRetainedCoverageFingerprints).
void syncCoverageCellCache(const std::string& fingerprint) {
  CoverageCellCache& cache = coverageCellCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (cache.fingerprint == fingerprint && cache.cellsByFingerprint.count(fingerprint) != 0) return;
  const bool retained = cache.cellsByFingerprint.count(fingerprint) != 0;
  cache.fingerprint = fingerprint;
  const auto seen = std::find(cache.recency.begin(), cache.recency.end(), fingerprint);
  if (seen != cache.recency.end()) cache.recency.erase(seen);
  cache.recency.push_back(fingerprint);
  cache.cellsByFingerprint[fingerprint];
  std::string evicted;
  while (cache.recency.size() > kRetainedCoverageFingerprints) {
    evicted = dispatchValueHashHex(cache.recency.front());
    cache.cellsByFingerprint.erase(cache.recency.front());
    cache.recency.pop_front();
  }
  // A selection that is not retained is a full admission sweep (minutes, GBs of transient RSS): name the
  // inputs it is keyed on, so a sweep can be attributed to the one input that differs from the cell sets
  // already held (a set/restore that does not return an input to its earlier canonical value, a profile
  // registered later, ...).
  if (DSP_DIAG_ENABLED(MEMORY)) {
    const config::DispatchEpoch& epoch = config::DispatchEpoch::getInstance();
    std::string inputs;
    for (int i = 0; i < static_cast<int>(config::DispatchInput::COUNT_); ++i) {
      const auto input = static_cast<config::DispatchInput>(i);
      inputs += std::string(" ") + config::dispatchInputName(input) + "={" + epoch.canonicalText(input) + "}";
    }
    // The row count + engine profile keys part of the fingerprint (everything before its dispatch line).
    const size_t dispatchAt = fingerprint.rfind("\ndispatch=");
    const std::string rowsAndProfiles = dispatchAt == std::string::npos ? fingerprint : fingerprint.substr(0, dispatchAt);
    DSP_DIAG(MEMORY,
             "catalog coverage cells: %s fingerprint=%s evicted=%s retainedSets=%zu rowsAndProfiles=%s epoch=%s%s",
             retained ? "RETAINED" : "NEW_SWEEP", dispatchValueHashHex(fingerprint).c_str(),
             evicted.empty() ? "-" : evicted.c_str(), cache.recency.size(),
             dispatchValueHashHex(rowsAndProfiles).c_str(), epoch.describe().c_str(), inputs.c_str());
  }
}

// The value `argument` takes to select output type `type`: the type's code under the argument's own
// codec when the row declares one, else its DataType ordinal. False, with `value` untouched, for a
// type the codec has no code for.
bool outputTypeArgumentValue(const IArgParamSpec& argument, DataType type, int64_t& value) {
  if (!argument.hasTypeCodec()) {
    value = static_cast<int64_t>(type);
    return true;
  }
  const LongType code = argument.codeOfType(type);
  if (code < 0) return false;
  value = static_cast<int64_t>(code);
  return true;
}

// The type native writes output 0 at for `row`'s sample at `base` when the call requests output 0 at `dArg` through
// D_ARG(0) (OperandTypeOverride::outputDArg); UNKNOWN when native refuses that call. The question is native's: an
// exception is its answer, not the caller's error.
DataType nativeRowSampleOutputTypeAtDArg(const KernelSpec& row, DataType base, DataType dArg) {
  try {
    const ErrorContextProbeGuard callerError;
    OperandTypeOverride requested;
    requested.outputDArg = dArg;
    bool accepts = false;
    const SlotDescriptor sample = describeRowSampleWithOperandType(row, base, DeviceProfile{}, requested, accepts);
    return accepts && !sample.outputs.empty() ? sample.outputs[0].type : DataType::UNKNOWN;
  } catch (const std::exception&) {
    return DataType::UNKNOWN;
  }
}

sd::ops::OpDescriptor* rowOpDescriptor(const KernelSpec& row) {
  if (row.descriptorHash == 0) return nullptr;
  sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(row.descriptorHash);
  return op != nullptr ? op->getOpDescriptor() : nullptr;
}

bool isFp8StorageType(DataType type) {
  return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2;
}

// True when `row`'s OpDescriptor does not already reject output 0 typed `target` under swept `base`.
// Delegates directly to sd::ops::admitLegalizedOutputDataType (LegalizedOutputAdmission.h:43 -- the same
// single-source predicate nativeValidatesSampleTypes applies at RowDispatchDescribe.cpp:916) over the
// sample's own kernelCoverageProbeInputTypes, with zero re-derivation of same-mode/inherit/checkOutputMatch.
// Used ONLY on D_ARG-carrying probes (memoizedOutputDArgKeyed and coverageKeysOf's dArgKeyed loop) where
// RowDispatchDescribe.cpp:1161-1199's numDArgs==0 re-selection cannot fire.
bool descriptorCanAdmitSampleOutput0(const KernelSpec& row, DataType base, DataType target) {
  sd::ops::OpDescriptor* descriptor = rowOpDescriptor(row);
  if (descriptor == nullptr || descriptor->getNumberOfOutputs() == 0) return true;
  if (isFp8StorageType(target) && descriptor->declaresFp8Legalization()) return true;
  // Pass numInputs=0 so kernelCoverageProbeInputTypes uses kernelCoverageProbeArity(&row) (minVariadicInputs for
  // variadicFold rows, row.numInputs otherwise), matching buildKernelCoverageProbeSlot's slot.wiring.numInputs.
  std::vector<DataType> inputTypes = kernelCoverageProbeInputTypes(&row, base, 0);
  for (const auto& lit : row.literalIntInputs)
    if (lit.operandIndex >= 0 && static_cast<size_t>(lit.operandIndex) < inputTypes.size())
      inputTypes[static_cast<size_t>(lit.operandIndex)] = lit.dtype;
  const std::vector<DataType> outputTypes = {target};
  const std::vector<LongType> noIArgs;
  const std::vector<double> noTArgs;
  const std::vector<bool> noBArgs;
  const DataType sameModeInput = inputTypes.empty() ? target : inputTypes[0];
  return sd::ops::admitLegalizedOutputDataType(*descriptor, 0, target, sameModeInput, inputTypes, outputTypes, noIArgs,
                                               noTArgs, noBArgs) == sd::ops::OutputDataTypeAdmission::ADMITTED;
}

struct SampleOutputProbeKey {
  const KernelSpec* canonicalRow = nullptr;
  DataType base = DataType::UNKNOWN;
  DataType dArg = DataType::UNKNOWN;
  std::vector<std::pair<int, int64_t>> iArgs;

  bool operator<(const SampleOutputProbeKey& other) const {
    return std::tie(canonicalRow, base, dArg, iArgs) <
           std::tie(other.canonicalRow, other.base, other.dArg, other.iArgs);
  }
};

SampleOutputProbeKey makeSampleOutputProbeKey(const KernelSpec* canonicalRow, const KernelSpec& callRow, DataType base,
                                              DataType dArg) {
  SampleOutputProbeKey key;
  key.canonicalRow = canonicalRow;
  key.base = base;
  key.dArg = dArg;
  key.iArgs.reserve(callRow.iArgDefaults.size());
  for (const IArgParamSpec& argument : callRow.iArgDefaults)
    key.iArgs.emplace_back(argument.iArgIndex, argument.defaultValue);
  return key;
}

// Process-wide memo of key-discovery shape-function probes keyed on (canonical row pointer, base, D_ARG(0),
// iArg call form), so repeated queries across outputTypeArgumentOf, memoizedOutputDArgKeyed,
// outputCellBaseRefusal and coverageKeysOf never re-execute native shape functions. Bypasses the memo when
// an EmissionOracleTape is bound so recordEmissionOracle never misses an oracle record. Computed outside the lock.
DataType memoizedSampleOutputProbe(const KernelSpec* canonicalRow, const KernelSpec& callRow, DataType base,
                                   DataType dArg) {
  if (dArg == DataType::UNKNOWN && boundEmissionOracleTape() != nullptr)
    return nativeRowSampleOutputType(callRow, base);
  static std::mutex mutex;
  static std::map<SampleOutputProbeKey, DataType> memo;
  SampleOutputProbeKey key = makeSampleOutputProbeKey(canonicalRow, callRow, base, dArg);
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = memo.find(key);
    if (found != memo.end()) return found->second;
  }
  const DataType written = dArg == DataType::UNKNOWN ? nativeRowSampleOutputType(callRow, base)
                                                     : nativeRowSampleOutputTypeAtDArg(callRow, base, dArg);
  std::lock_guard<std::mutex> lock(mutex);
  return memo.emplace(std::move(key), written).first->second;
}

// The position, in row.iArgDefaults, of the integer argument native's shape function returns as
// output 0's type (cast's and bitcast's target type), or -1. Asked of native, not declared on the
// row: the entry's value must be the code of the type output 0 is written at under every swept base
// type native accepts, and with the entry set to another type code the output must be written at
// that code under a base type other than it -- for two codes, so a row that writes its input's
// type, or one fixed type, does not qualify. Only an entry that already states the written type
// is ever set to another value, so no unrelated argument (an axis, a count) is probed. An argument
// the row declares a type codec for (IArgParamSpec::typeOfCode / codeOfType: ggml_dequantize's
// outputDtype) states and is probed in that codec's codes and types; every other argument in
// DataType ordinals. Used by the call-form census below and by the operand-dtype census further down.
int outputTypeArgumentOf(const KernelSpec& row, uint32_t swept) {
  if (row.iArgDefaults.empty()) return -1;
  std::vector<std::pair<DataType, DataType>> written;  // (base type, the type output 0 is written at)
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((swept & bit.first) == 0) continue;
    const DataType base = kernelDTypeBitToDataType(bit.first);
    if (base == DataType::UNKNOWN) continue;
    const DataType type = memoizedSampleOutputProbe(&row, row, base, DataType::UNKNOWN);
    if (type != DataType::UNKNOWN) written.emplace_back(base, type);
  }
  if (written.empty()) return -1;
  for (size_t k = 0; k < row.iArgDefaults.size(); ++k) {
    const IArgParamSpec& argument = row.iArgDefaults[k];
    bool states = true;
    for (const auto& call : written) {
      int64_t stated = 0;
      states = states && outputTypeArgumentValue(argument, call.second, stated) && stated == argument.defaultValue;
    }
    if (!states) continue;
    // Two types an ordinal argument can always name; every type a codec encodes.
    std::vector<DataType> probes;
    if (argument.hasTypeCodec()) {
      for (const auto& bit : kernelDTypeBitNames()) {
        const DataType type = kernelDTypeBitToDataType(bit.first);
        int64_t unused = 0;
        if (type != DataType::UNKNOWN && outputTypeArgumentValue(argument, type, unused)) probes.push_back(type);
      }
    } else {
      probes = {DataType::INT16, DataType::DOUBLE};
    }
    size_t followedProbes = 0;
    bool contradicted = false;
    for (const DataType probe : probes) {
      KernelSpec retyped = row;
      outputTypeArgumentValue(argument, probe, retyped.iArgDefaults[k].defaultValue);
      bool accepted = false;
      bool followed = false;
      for (const auto& call : written) {
        if (call.first == probe) continue;
        // Do not pre-skip on descriptorCanAdmitSampleOutput0 here: an unrelated codec argument that ignores
        // the retyped value still returns call.second (accepted && !followed), which must set contradicted=true.
        const DataType type = memoizedSampleOutputProbe(&row, retyped, call.first, DataType::UNKNOWN);
        if (type == DataType::UNKNOWN) continue;  // native rejects this base type with that target
        accepted = true;
        followed = type == probe;
        break;
      }
      if (accepted && followed)
        ++followedProbes;
      else if (accepted || !argument.hasTypeCodec())
        contradicted = true;  // native wrote another type; or an ordinal probe no base type reached
    }
    if (!contradicted && followedProbes >= 2) return static_cast<int>(k);
  }
  return -1;
}

// The memo behind nativeCoverageKeyedRow and coverageKeysOf: `row`'s outputTypeArgumentOf over its
// own swept dtypes. outputTypeArgumentOf asks native's shape function, so it runs once per row, and
// never inside an op execution once the execution ledger has warmed the memo
// (nativeCoverageWarmKeyedRows). Computed outside the lock: the shape-function probe takes no lock of
// this file's, and two threads missing the same row compute the same deterministic answer.
int memoizedOutputTypeArgument(const KernelSpec* row) {
  static std::mutex mutex;
  static std::map<const KernelSpec*, int> memo;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = memo.find(row);
    if (found != memo.end()) return found->second;
  }
  const int argument = outputTypeArgumentOf(*row, effectiveKernelSpecDtypes(row));
  std::lock_guard<std::mutex> lock(mutex);
  return memo.emplace(row, argument).first->second;
}

// Whether `row`'s output 0 type is a FREE dArg: the call's D_ARG(0) names it (DeclarableReductionOp's norm z, argmax's
// index type, matmul's output). The census then keys the row by (dtype, target) as it keys an output-type iArg
// (coverageKeysOf), so a lane's verdict on norm(F32 -> F16) is never read off norm(F32 -> F32).
// Asked of native, never declared on the row. The bases are the first two swept bases native accepts the default call
// at. For each probe type (HALF, DOUBLE, INT32, INT64), D_ARG(0) is set to the probe under the first of those bases
// that is not the probe, and native's written output 0 type is read. The row is keyed when it is the probe for two
// probes. A probe native remaps (a float-only output asked for INT32 writes FLOAT) is no contradiction: the type
// written is that call's own key.
// It is never keyed when:
// - an iArg already selects the output type (memoizedOutputTypeArgument);
// - the row's DArgs bind the census dtype (sampleDTypeArgumentCount);
// - the row's dtype cell is output 0;
// - admitLegalizedOutputDataType cannot admit at least two of the four non-FP8 probes as output 0 under a base != probe.
// Memoized per row; the probe takes no lock of this file's.
bool memoizedOutputDArgKeyed(const KernelSpec* row) {
  static std::mutex mutex;
  static std::map<const KernelSpec*, bool> memo;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = memo.find(row);
    if (found != memo.end()) return found->second;
  }
  bool keyed = false;
  if (row != nullptr && row->sampleDTypeArgumentCount == 0 && memoizedOutputTypeArgument(row) < 0 &&
      !kernelCoverageDtypeCell(row).isOutput) {
    // Pre-filter the four non-FP8 probes through admitLegalizedOutputDataType (descriptorCanAdmitSampleOutput0)
    // using a non-probe base before building any sample: if fewer than two probes can possibly be admitted as
    // output 0 for a base != probe, followed >= 2 is impossible and neither base discovery nor D_ARG(0) probing
    // needs to run.
    std::vector<DataType> eligibleProbes;
    eligibleProbes.reserve(4);
    for (const DataType probe : {DataType::HALF, DataType::DOUBLE, DataType::INT32, DataType::INT64}) {
      if (descriptorCanAdmitSampleOutput0(*row, DataType::FLOAT32, probe)) eligibleProbes.push_back(probe);
    }
    if (eligibleProbes.size() >= 2) {
      const uint32_t swept = effectiveKernelSpecDtypes(row);
      std::vector<DataType> accepted;
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((swept & bit.first) == 0) continue;
        const DataType base = kernelDTypeBitToDataType(bit.first);
        if (base == DataType::UNKNOWN) continue;
        if (memoizedSampleOutputProbe(row, *row, base, DataType::UNKNOWN) == DataType::UNKNOWN) continue;
        accepted.push_back(base);
        if (accepted.size() == 2) break;
      }
      size_t followed = 0;
      for (size_t idx = 0; idx < eligibleProbes.size(); ++idx) {
        const size_t remaining = eligibleProbes.size() - idx;
        if (followed >= 2 || followed + remaining < 2) break;
        const DataType probe = eligibleProbes[idx];
        DataType base = DataType::UNKNOWN;
        for (const DataType candidate : accepted)
          if (candidate != probe) {
            base = candidate;
            break;
          }
        if (base == DataType::UNKNOWN || !descriptorCanAdmitSampleOutput0(*row, base, probe)) continue;
        if (memoizedSampleOutputProbe(row, *row, base, probe) == probe) ++followed;
      }
      keyed = followed >= 2;
    }
  }
  std::lock_guard<std::mutex> lock(mutex);
  return memo.emplace(row, keyed).first->second;
}
}  // namespace

// KernelLaneCoverage.h. The one key function of the row census, the native identity census and the
// execution ledger (ADR-0151 section 3).
// A row whose dtype cell is output 0 (kernelCoverageDtypeCell: a generator, or every input literal-pinned, e.g.
// ggml_dequantize) is not keyed even when an argument selects its output type: its cell IS the type output 0 is
// written at, so its only call per cell is (cell, cell) and the execution ledger, which reads that same output,
// names it plainly. coverageKeysOf gives such a row one plain key per base whose call names the base.
bool nativeCoverageKeyedRow(const KernelSpec* row) {
  return row != nullptr && (memoizedOutputTypeArgument(row) >= 0 || memoizedOutputDArgKeyed(row)) &&
         !kernelCoverageDtypeCell(row).isOutput;
}

int nativeCoverageOutputTypeArgument(const KernelSpec* row) {
  return row == nullptr ? -1 : memoizedOutputTypeArgument(row);
}

std::string nativeCoverageCellKey(const KernelSpec* row, DataType cell, DataType output) {
  if (!nativeCoverageKeyedRow(row)) return nativeCoverageDtypeName(cell);
  return nativeCoverageDtypeName(cell) + '>' + nativeCoverageDtypeName(output);
}

void nativeCoverageWarmKeyedRows() {
  registerBuiltinKernelSpecs();
  LaunchContext::defaultContext();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
    if (row != nullptr) (void)nativeCoverageKeyedRow(row);
}

namespace {
// One census key of a row (KernelLaneCoverage.h's KernelLaneCoverageCell): the swept dtype cell and,
// for a keyed row (nativeCoverageKeyedRow), the type output 0 is written at together with the value
// of the row's output-type argument that selects it. `token` is the cell's dtype name in every
// record, cell-cache key and export -- nativeCoverageCellKey's, so a census cell and an execution
// ledger record of the same call carry the same name.
struct CoverageKey {
  DataType base = DataType::UNKNOWN;
  DataType target = DataType::UNKNOWN;  // UNKNOWN: the row is not keyed
  std::string token;
  int typeArgument = -1;    // the output-type argument's position in row.iArgDefaults; -1 when not keyed
  int64_t targetValue = 0;  // that argument's value naming `target`
  // A free-dArg output row's key (memoizedOutputDArgKeyed) whose target is not the type the row's default call writes:
  // its call requests `target` through D_ARG(0) (OperandTypeOverride::outputDArg). False for every other key.
  bool outputDArg = false;
};

// The type value `value` of output-type argument `argument` names: its codec's decoding, else the
// DataType ordinal (outputTypeArgumentValue's inverse).
DataType outputTypeOfArgumentValue(const IArgParamSpec& argument, int64_t value) {
  if (argument.hasTypeCodec()) return argument.typeOfCode(static_cast<LongType>(value));
  return static_cast<DataType>(value);
}

// Why `base` is no cell of the cell-is-output row `row` (kernelCoverageDtypeCell isOutput) whose output type
// argument `typeArgument` selects the type output 0 is written at: the argument cannot name `base`, or
// native's shape function writes another type when it does. Empty when `base` is a cell; `value` is then
// the argument value naming it.
std::string outputCellBaseRefusal(const KernelSpec& row, int typeArgument, DataType base, int64_t& value) {
  const IArgParamSpec& argument = row.iArgDefaults[static_cast<size_t>(typeArgument)];
  const std::string argumentName = argument.name.empty() ? std::string("outputType") : argument.name;
  if (!outputTypeArgumentValue(argument, base, value))
    return "argument '" + argumentName + "' cannot name " + nativeCoverageDtypeName(base);
  KernelSpec retyped = row;
  retyped.iArgDefaults[static_cast<size_t>(typeArgument)].defaultValue = value;
  const DataType written = memoizedSampleOutputProbe(&row, retyped, base, DataType::UNKNOWN);
  if (written != base)
    return "native writes " + nativeCoverageDtypeName(written) + " when argument '" + argumentName + "' names " +
           nativeCoverageDtypeName(base);
  return std::string();
}

// The keys of `row` at swept dtype `base`. A row that is not keyed has the one key {base}. A keyed row
// has one key per type native writes output 0 at under `base` when the output-type argument names it:
// every nativeCoverageDtypes() type the argument can name, kept when native's shape function writes
// exactly that type for the retyped call. The pairs, not the base alone, are the cells: a lane's
// verdict on cast(F32 -> I64) is never read off cast(F32 -> the row's default target), and a
// bitcast target of another width is its own cell, not a call form folded into the base's. A base
// under which native writes no target keeps the default call's key, so its cell (a decline, an invalid
// sample) is still reported. `unboundName` names a mask bit that binds no DataType (base UNKNOWN):
// such a cell is decided before any sample exists, and no execution can record it. Memoized per
// (row, base): each kept pair costs one shape-function probe.
std::vector<CoverageKey> coverageKeysOf(const KernelSpec* row, DataType base, const std::string& unboundName) {
  const int typeArgument = row == nullptr ? -1 : memoizedOutputTypeArgument(row);
  // A free-dArg output row (memoizedOutputDArgKeyed) is keyed with no output-type iArg.
  const bool dArgKeyed = typeArgument < 0 && nativeCoverageKeyedRow(row);
  if ((typeArgument < 0 && !dArgKeyed) || base == DataType::UNKNOWN) {
    CoverageKey key;
    key.base = base;
    key.token = base == DataType::UNKNOWN ? unboundName : nativeCoverageCellKey(row, base, DataType::UNKNOWN);
    return {key};
  }
  static std::mutex mutex;
  static std::map<std::pair<const KernelSpec*, DataType>, std::vector<CoverageKey>> memo;
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = memo.find(std::make_pair(row, base));
    if (found != memo.end()) return found->second;
  }
  std::vector<CoverageKey> keys;
  if (dArgKeyed) {
    // A free-dArg output row: one key per nativeCoverageDtypes() type native writes output 0 at when D_ARG(0) requests
    // it under `base`. The type the row's default call writes is that call (no DArg). Every other type is a call
    // requesting it (CoverageKey::outputDArg). A base under which no request is written keeps the default call's key,
    // so its cell (a decline, an invalid sample) is still reported.
    const DataType written = memoizedSampleOutputProbe(row, *row, base, DataType::UNKNOWN);
    for (const auto& type : nativeCoverageDtypes()) {
      if (!descriptorCanAdmitSampleOutput0(*row, base, type.first)) continue;
      if (memoizedSampleOutputProbe(row, *row, base, type.first) != type.first) continue;
      CoverageKey key;
      key.base = base;
      key.target = type.first;
      key.outputDArg = type.first != written;
      key.token = nativeCoverageCellKey(row, base, type.first);
      keys.push_back(std::move(key));
    }
    if (keys.empty()) {
      CoverageKey key;
      key.base = base;
      key.target = written != DataType::UNKNOWN ? written : base;
      key.token = nativeCoverageCellKey(row, base, key.target);
      keys.push_back(std::move(key));
    }
    std::lock_guard<std::mutex> lock(mutex);
    return memo.emplace(std::make_pair(row, base), std::move(keys)).first->second;
  }
  const IArgParamSpec& argument = row->iArgDefaults[static_cast<size_t>(typeArgument)];
  if (!nativeCoverageKeyedRow(row)) {
    // The cell is output 0 (nativeCoverageKeyedRow): one plain key, whose call names `base` through the
    // output-type argument. A base the argument cannot name, or that native does not write when it is
    // named, is no cell of the row (outputCellBaseRefusal; the census states why): a cell labelled with
    // `base` on a call that writes another type would be a mislabelled cell.
    int64_t value = 0;
    if (outputCellBaseRefusal(*row, typeArgument, base, value).empty()) {
      CoverageKey key;
      key.base = base;
      key.token = nativeCoverageCellKey(row, base, DataType::UNKNOWN);
      key.typeArgument = typeArgument;
      key.targetValue = value;
      keys.push_back(std::move(key));
    }
    std::lock_guard<std::mutex> lock(mutex);
    return memo.emplace(std::make_pair(row, base), std::move(keys)).first->second;
  }
  for (const auto& type : nativeCoverageDtypes()) {
    CoverageKey key;
    key.base = base;
    key.target = type.first;
    key.typeArgument = typeArgument;
    // A type the argument's codec has no code for is not a call the op can express.
    if (!outputTypeArgumentValue(argument, type.first, key.targetValue)) continue;
    KernelSpec retyped = *row;
    retyped.iArgDefaults[static_cast<size_t>(typeArgument)].defaultValue = key.targetValue;
    if (memoizedSampleOutputProbe(row, retyped, base, DataType::UNKNOWN) != type.first) continue;
    key.token = nativeCoverageCellKey(row, base, type.first);
    keys.push_back(std::move(key));
  }
  if (keys.empty()) {
    CoverageKey key;
    key.base = base;
    key.typeArgument = typeArgument;
    key.targetValue = argument.defaultValue;
    key.target = outputTypeOfArgumentValue(argument, argument.defaultValue);
    key.token = nativeCoverageCellKey(row, base, key.target);
    keys.push_back(std::move(key));
  }
  std::lock_guard<std::mutex> lock(mutex);
  return memo.emplace(std::make_pair(row, base), std::move(keys)).first->second;
}

// Every census key of a native identity: its native dtype cells (NONE for an identity with none, so a
// zero-type selective build still names it on every lane), each expanded by coverageKeysOf over the
// identity's row. The execution ledger keys a recorded call through the same nativeCoverageCellKey.
std::vector<CoverageKey> identityCoverageKeys(const NativeCoverageIdentity& identity) {
  // A legacy execution reaches the ledger with no row of its own (its descriptor is the shared
  // "LegacyOp" one), so the ledger keys it plain; a keyed row behind a legacy identity would make the
  // census and the ledger name its cells two ways.
  // A free-dArg output row's legacy alias (IndexMax onto argmax) passes no DArg, so its one call per base is the row's
  // default call. The ledger keys a legacy execution plain, so the census names that call plain too.
  if (identity.legacy && nativeCoverageKeyedRow(identity.row) && memoizedOutputTypeArgument(identity.row) < 0) {
    auto plain = identity.dtypes;
    if (plain.empty()) plain.emplace_back(DataType::UNKNOWN, kNoCoverageDtypeToken);
    std::vector<CoverageKey> keys;
    for (const auto& dtype : plain) {
      CoverageKey key;
      key.base = dtype.first;
      key.token = dtype.second;
      keys.push_back(std::move(key));
    }
    return keys;
  }
  if (identity.legacy && nativeCoverageKeyedRow(identity.row))
    throw std::runtime_error("legacy identity " + identity.key + " maps to row '" + identity.row->name +
                             "', whose output type is a call argument: the execution ledger keys legacy executions "
                             "by their dtype cell alone, so this identity's keyed cells could not be joined");
  auto dtypes = identity.dtypes;
  if (dtypes.empty()) dtypes.emplace_back(DataType::UNKNOWN, kNoCoverageDtypeToken);
  std::vector<CoverageKey> keys;
  for (const auto& dtype : dtypes)
    for (CoverageKey& key : coverageKeysOf(identity.row, dtype.first, dtype.second)) keys.push_back(std::move(key));
  return keys;
}

// The census key of `row`'s default call at `base`: the key whose target the row's own output-type
// argument already selects (the one key of a row that is not keyed), else the base's first key.
CoverageKey defaultCallKey(const KernelSpec* row, DataType base, const std::string& baseName) {
  std::vector<CoverageKey> keys = coverageKeysOf(row, base, baseName);
  if (keys.empty())
    throw std::runtime_error("defaultCallKey: '" + (row == nullptr ? std::string("<no row>") : row->name) +
                             "' has no census cell at " + baseName + " (COVERAGE_BASE_NOT_A_CELL)");
  for (CoverageKey& key : keys)
    if (key.typeArgument < 0 ? !key.outputDArg
                             : key.targetValue == row->iArgDefaults[static_cast<size_t>(key.typeArgument)].defaultValue)
      return key;
  return keys.front();
}

// Every census key of `spec`, in sweep order: its swept dtypes (effectiveKernelSpecDtypes) in
// kernelDTypeBitNames() order, each expanded by coverageKeysOf.
std::vector<CoverageKey> rowCoverageKeys(const KernelSpec* spec) {
  std::vector<CoverageKey> keys;
  const uint32_t admitted = effectiveKernelSpecDtypes(spec);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((admitted & bit.first) == 0) continue;
    for (CoverageKey& key : coverageKeysOf(spec, kernelDTypeBitToDataType(bit.first), bit.second))
      keys.push_back(std::move(key));
  }
  return keys;
}

// ADR-0194 section 6d (R-1): the census's call of `row` with `iArgDefaults` (a keyed call, a call form, a RowGraph's
// keyed call). Everything downstream of a sample -- variadic resolution's cache and its resolved program's name,
// spellKey, an artifact's identity -- names and keys a program by its registered identity, never by its address, so
// the call is a registered program: `row` itself when `iArgDefaults` are the row's own, else the row's call interned
// (internProgramSpec, process lifetime) under the row's identity plus its iArgs. Never a copy of the row: a copy has no
// identity (programIdentityName THROWs, which the census filed as PROBE_INVALID for every keyed call of a variadicFold
// row) and its address dies with the caller's frame. `row` must itself carry an identity.
const KernelSpec& censusCallRow(const KernelSpec& row, const std::vector<IArgParamSpec>& iArgDefaults) {
  bool own = iArgDefaults.size() == row.iArgDefaults.size();
  for (size_t i = 0; own && i < iArgDefaults.size(); ++i)
    own = iArgDefaults[i].iArgIndex == row.iArgDefaults[i].iArgIndex &&
          iArgDefaults[i].defaultValue == row.iArgDefaults[i].defaultValue;
  if (own) return row;
  std::string what = "censusCall:";
  for (const IArgParamSpec& argument : iArgDefaults)
    what += std::to_string(argument.iArgIndex) + "=" + std::to_string(argument.defaultValue) + ";";
  KernelSpec call = row;
  call.iArgDefaults = iArgDefaults;
  return *internProgramSpec(programIdentityName(&row) + "|" + what, call);
}
}  // namespace

// KernelLaneCoverage.h: the census keys of `row` at `base`, each with the row its call is described from.
std::vector<NativeCoverageCellCall> nativeCoverageCellCalls(const KernelSpec& row, DataType base) {
  std::vector<NativeCoverageCellCall> calls;
  for (const CoverageKey& key : coverageKeysOf(&row, base, nativeCoverageDtypeName(base))) {
    NativeCoverageCellCall call;
    call.base = key.base;
    call.target = key.target;
    call.token = key.token;
    std::vector<IArgParamSpec> iArgs = row.iArgDefaults;
    if (key.typeArgument >= 0)
      iArgs[static_cast<size_t>(key.typeArgument)].defaultValue = key.targetValue;
    call.row = &censusCallRow(row, iArgs);
    if (key.outputDArg) call.outputDArg = key.target;
    calls.push_back(std::move(call));
  }
  return calls;
}

namespace {

// A row's default call form is the one its iArgDefaults state, and it is one call: a scan's default
// {exclusive, reverse} with no axis is the whole-array scan, a real call form that a lane may decline,
// and not the call a graph issues (one explicit axis). The census cell of an engine is its best verdict
// over every coverage profile (ADR-0141), and the same rule holds over the call forms the row's own
// contract admits: these are the additional forms probed for a cell whose default form is not
// admitted. Each is the row's call with its iArgDefaults changed (censusCallRow), built into a sample exactly as the
// operand-dtype census builds one, so the forms only ADD probes: the default form's sample, the native
// dtype mask and the row are untouched.
//   * SCAN rows whose sample carries exactly the two {exclusive, reverse} iArgs and no wired axis
//     (cumsum, cumprod, cumsum_bp, cumprod_bp, cumprod_bp_scan) on a sample of rank >= 2: the same
//     call with one explicit contiguous trailing axis appended (ScanContract: iArgs[2:]).
// An output-type argument (bitcast's newType, cast's target) is not a call form: every type it selects
// is its own census key (coverageKeysOf), so no target's verdict stands in for another's.
struct CallForm {
  std::string name;
  std::vector<IArgParamSpec> iArgDefaults;
};

std::vector<CallForm> callFormsOf(const KernelSpec* spec, const SlotDescriptor* defaultSample) {
  std::vector<CallForm> forms;
  if (spec == nullptr) return forms;
  if (spec->category == KernelCategory::SCAN && spec->iArgDefaults.size() == 2 && defaultSample != nullptr &&
      !defaultSample->inputs.empty()) {
    const bool leading = (spec->iArgDefaults[0].iArgIndex == 0 && spec->iArgDefaults[1].iArgIndex == 1) ||
                         (spec->iArgDefaults[0].iArgIndex == 1 && spec->iArgDefaults[1].iArgIndex == 0);
    // ScanContract: the axis is wired as input minWidth when present, so a sample with minWidth inputs
    // and two iArgs is the whole-array form (no axis input, no trailing iArgs).
    const bool backward = spec->scanArgs.dataOperandIndex < 0 || spec->scanArgs.expansion != ScanExpansion::NONE;
    const size_t minWidth = backward ? 2 : 1;
    const size_t rank = defaultSample->inputs[0].shape.size();
    if (leading && defaultSample->inputs.size() == minWidth && defaultSample->iArgs.size() == 2 && rank >= 2) {
      CallForm form;
      form.name = "axis=" + std::to_string(rank - 1);
      form.iArgDefaults = spec->iArgDefaults;
      IArgParamSpec axis;
      axis.name = "axis";
      axis.iArgIndex = 2;
      axis.defaultValue = static_cast<int64_t>(rank) - 1;
      form.iArgDefaults.push_back(axis);
      forms.push_back(std::move(form));
    }
  }
  return forms;
}

// The suffix a checkable lane's census walk appends to every cell name (its profile set): that walk names a row's own
// cell "<row>@profiles=<hash>" and an alternative's "<row>@<selector>@profiles=<hash>".
constexpr const char* kCheckableProfileSuffix = "@profiles=";

// ADR-0141 (2026-11-27): one RowGraph of a row that declares several, as the census sweeps it. rowGraphCandidates
// supplies them: the row's primary composite, then every compositeAlternatives entry. `selector` is the graph's census
// selector (rowGraphSelector) and `row` the row as the graph's declared call issues it (rowGraphSampleRow).
// `statesIArgs` / `declaresLiterals`: the graph declares its own iArgs / literal integer operands
// (RowGraph::sampleIArgs / sampleLiteralIntInputs), which its census records state for a harness. `statesBArgs` /
// `passesNoIArgs`: the graph declares its own bArgs / a call without iArgs (RowGraph::sampleBArgs /
// sampleWithoutIArgs), stated the same way.
struct RowGraphAlternative {
  std::string selector;
  KernelSpec row;
  bool statesIArgs = false;
  bool declaresLiterals = false;
  bool statesBArgs = false;
  bool passesNoIArgs = false;
};

// The RowGraphs the census sweeps of `spec`, in selection order. Built once per row and never freed or resized: the
// census verdict cache and its memos (memoizedOutputTypeArgument) key on a row's address, so every walk and every cell
// of one graph must use the same KernelSpec. Empty for a row that declares one RowGraph or none; such a row's own
// cell is that graph's.
// Throws when:
// - two graphs of the row spell one selector (a selector names one call);
// - a keyed row's graph moves the output-type argument's iArgDefaults position (CoverageKey::typeArgument sets a
//   keyed call by position).
const std::vector<RowGraphAlternative>& rowGraphAlternativesOf(const KernelSpec& spec) {
  static std::mutex mutex;
  static auto* built = new std::map<const KernelSpec*, std::vector<RowGraphAlternative>>();
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = built->find(&spec);
    if (found != built->end()) return found->second;
  }
  std::vector<RowGraphAlternative> graphs;
  if (spec.composite != nullptr && !spec.compositeAlternatives.empty()) {
    const int typeArgument = memoizedOutputTypeArgument(&spec);
    std::set<std::string> selectors;
    for (const RowGraph* graph : rowGraphCandidates(spec)) {
      RowGraphAlternative alternative;
      alternative.selector = rowGraphSelector(*graph);
      if (!selectors.insert(alternative.selector).second) {
        const std::string message = "coverage census: row '" + spec.name +
                                    "' declares two RowGraphs whose declared samples both spell selector '" +
                                    alternative.selector + "'; a selector names one call";
        THROW_EXCEPTION(message.c_str());
      }
      alternative.row = rowGraphSampleRow(spec, *graph);
      alternative.statesIArgs = !graph->sampleIArgs.empty();
      alternative.declaresLiterals = !graph->sampleLiteralIntInputs.empty();
      alternative.statesBArgs = !graph->sampleBArgs.empty();
      alternative.passesNoIArgs = graph->sampleWithoutIArgs;
      if (typeArgument >= 0) {
        const size_t position = static_cast<size_t>(typeArgument);
        if (position >= alternative.row.iArgDefaults.size() ||
            alternative.row.iArgDefaults[position].iArgIndex != spec.iArgDefaults[position].iArgIndex) {
          const std::string message = "coverage census: row '" + spec.name + "': the RowGraph spelled '" +
                                      alternative.selector + "' moves output-type argument iArg " +
                                      std::to_string(spec.iArgDefaults[position].iArgIndex) + " off position " +
                                      std::to_string(position) + " of its iArgDefaults, so a keyed call cannot be " +
                                      "set on it";
          THROW_EXCEPTION(message.c_str());
        }
      }
      graphs.push_back(std::move(alternative));
    }
  }
  std::lock_guard<std::mutex> lock(mutex);
  std::vector<RowGraphAlternative>& held = built->emplace(&spec, std::move(graphs)).first->second;
  // ADR-0194 section 6d (R-1): each graph's call row is a program the census hands to dispatch, so it carries a
  // registered identity, the row's identity plus the graph's selector. Registered where it is held (never freed or
  // moved) and under the lock a reader takes: a racing builder's discarded vector is never registered, and registering
  // a held graph again under its own name is a no-op.
  for (RowGraphAlternative& graph : held)
    registerProgramIdentity(&graph.row, programIdentityName(&spec) + "|rowGraph:" + graph.selector);
  return held;
}

// Whether native accepts `graph`'s declared call at census key `key` (with a keyed call's output-type argument set as
// cachedEngineLaneCoverage sets it). A call native refuses is no call of the cell, so the conjunction skips it.
// `error` receives what building the call threw, which also answers false. Memoized per (graph row, key token).
bool rowGraphCallNativeAccepts(const RowGraphAlternative& graph, const CoverageKey& key, std::string& error) {
  static std::mutex mutex;
  static auto* memo = new std::map<std::pair<const KernelSpec*, std::string>, std::pair<bool, std::string>>();
  const auto memoKey = std::make_pair(&graph.row, key.token);
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = memo->find(memoKey);
    if (found != memo->end()) {
      error = found->second.second;
      return found->second.first;
    }
  }
  bool accepts = false;
  std::string what;
  try {
    // The question is native's; an exception is its answer, not the caller's error.
    const ErrorContextProbeGuard callerError;
    std::vector<IArgParamSpec> iArgs = graph.row.iArgDefaults;
    if (key.typeArgument >= 0) iArgs[static_cast<size_t>(key.typeArgument)].defaultValue = key.targetValue;
    OperandTypeOverride keyedType;
    if (key.outputDArg) keyedType.outputDArg = key.target;
    (void)describeRowSampleWithOperandType(censusCallRow(graph.row, iArgs), key.base, DeviceProfile{}, keyedType,
                                           accepts);
  } catch (const std::exception& e) {
    accepts = false;
    what = e.what();
  }
  std::lock_guard<std::mutex> lock(mutex);
  memo->emplace(memoKey, std::make_pair(accepts, what));
  error = what;
  return accepts;
}

// engineLaneCoverage for one cell, computed at most once per fingerprint.
// `sweep` and `name` (row name or native identity key) with the engine and
// dtype name identify the cell. Two threads missing the same cell both
// compute it; the walk is deterministic, so either result is the cell.
// The row sweep takes the best verdict over the row's call forms (callFormsOf) as well as over its
// coverage profiles: a default form that is not admitted is probed under each further form, and the
// first form of a better rank (central admission > native supply > decline; a tie keeps the default
// form) is the cell. The default form's verdict is never dropped: it stays in the cell's reason
// ("the default call form ... "), in `defaultForm`, and a decline of every form is the default form's.
// `key` (coverageKeysOf) is the cell: its base dtype is swept, its token names the cell everywhere,
// and a keyed call whose target is not the row's default is described from the row's call with the
// output-type argument set to the key's value (censusCallRow) -- the keyed call is the cell's call, recorded as its
// call form so a harness issues exactly that call.
CachedCoverageCell cachedEngineLaneCoverage(const char* sweep, const std::string& name,
                                            const RegisteredLaneTables& lane,
                                            const std::vector<DeviceProfile>& profiles, const KernelSpec* spec,
                                            const CoverageKey& key,
                                            std::map<std::pair<std::string, DataType>, SlotDescriptor>& samples,
                                            const NativeCoverageIdentity* identity) {
  const DataType dtype = key.base;
  const std::string& dtypeName = key.token;
  const bool rowSweep = std::strcmp(sweep, "row") == 0;
  // A declarable native identity's cell IS its row's default-call-form cell:
  // centralLaneCoverage reads `identity` only to retarget a LEGACY alias's
  // sample at the alias' own entry point, so for any other identity the walk
  // (same lane, profiles, (row, dtype) sample and dtype name) is the row
  // sweep's default form exactly. Both sweeps therefore file that cell under
  // one shared key and compute it once. Before, the identity sweep re-ran every
  // registered lane's real emission probe for every row and dtype a second time
  // (once more per alias): EmissionProbe.h's 8192-entry LRU is far smaller
  // than one sweep's probes, so a sequential sweep evicts every entry before
  // the other sweep could reuse it. The registered row sweeps name the cell by
  // its row (`name` == spec->name); the checkable-lane sweep's name carries its
  // profile set, which the shared key keeps, and identities sweep only
  // registered lanes.
  const bool sharesRowDefault =
      spec != nullptr && (rowSweep ? identity == nullptr
                                   : std::strcmp(sweep, "identity") == 0 && identity != nullptr && !identity->legacy);
  const std::string cellKey = std::string(sweep) + '\x1f' + lane.engine + '\x1f' + name + '\x1f' + dtypeName;
  const std::string defaultKey = sharesRowDefault ? std::string("row-default-form") + '\x1f' + lane.engine + '\x1f' +
                                                        (rowSweep ? name : std::string(spec->name)) + '\x1f' + dtypeName
                                                  : std::string();
  CoverageCellCache& cache = coverageCellCache();
  // The cell is filed under the fingerprint it was looked up under, so a sweep
  // that selects another fingerprint meanwhile never receives it.
  std::string fingerprint;
  CachedCoverageCell cell;
  bool haveDefaultForm = false;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    fingerprint = cache.fingerprint;
    const auto set = cache.cellsByFingerprint.find(fingerprint);
    if (set != cache.cellsByFingerprint.end()) {
      const auto found = set->second.find(cellKey);
      if (found != set->second.end()) return found->second;
      if (sharesRowDefault) {
        const auto shared = set->second.find(defaultKey);
        if (shared != set->second.end()) {
          cell = shared->second;
          haveDefaultForm = true;
        }
      }
    }
  }
  // An identity's cell is the shared cell itself: it is not filed a second time.
  if (haveDefaultForm && !rowSweep) return cell;
  // The keyed call's own sample, filed under (row, base) where centralLaneCoverage reads it, when the
  // key's target is not the one the row's default call already writes.
  const bool keyedArgumentCall =
      spec != nullptr && key.typeArgument >= 0 &&
      key.targetValue != spec->iArgDefaults[static_cast<size_t>(key.typeArgument)].defaultValue;
  // A free-dArg output key's call requests its target through D_ARG(0) (coverageKeysOf).
  const bool keyedCall = keyedArgumentCall || (spec != nullptr && key.outputDArg);
  OperandTypeOverride keyedType;
  if (key.outputDArg) keyedType.outputDArg = key.target;
  // The keyed call's iArgs: the row's own, with the key's output-type argument set to its target.
  std::vector<IArgParamSpec> keyedIArgs = spec != nullptr ? spec->iArgDefaults : std::vector<IArgParamSpec>();
  if (keyedArgumentCall) keyedIArgs[static_cast<size_t>(key.typeArgument)].defaultValue = key.targetValue;
  std::map<std::pair<std::string, DataType>, SlotDescriptor> keyedSamples;
  if (keyedCall) {
    SlotDescriptor keyedSample;
    try {
      bool nativeAccepts = false;
      keyedSample = describeRowSampleWithOperandType(censusCallRow(*spec, keyedIArgs), dtype, DeviceProfile{},
                                                     keyedType, nativeAccepts);
      if (!nativeAccepts && keyedSample.rejection.empty())
        keyedSample.rejection = "native does not accept the keyed call " + dtypeName;
    } catch (const std::exception& e) {
      keyedSample = SlotDescriptor();
      keyedSample.rejection = "the keyed call " + dtypeName + " could not be built: " + e.what();
    }
    keyedSamples.emplace(std::make_pair(spec->name, dtype), std::move(keyedSample));
  }
  std::map<std::pair<std::string, DataType>, SlotDescriptor>& cellSamples = keyedCall ? keyedSamples : samples;
  {
    CoverageCellRssScope rssScope(sweep, lane.engine, name, dtypeName);
    if (!haveDefaultForm) {
      std::ostringstream perProfile;
      cell.row = engineLaneCoverage(lane, profiles, spec, dtype, dtypeName, cellSamples, cell.production,
                                    sharesRowDefault ? nullptr : identity, &perProfile, cell.centralProgram,
                                    &cell.probe, &cell.profileDefects);
      cell.perProfile = perProfile.str();
      cell.defaultForm = cell.row;
      if (keyedArgumentCall) {
        const IArgParamSpec& argument = spec->iArgDefaults[static_cast<size_t>(key.typeArgument)];
        cell.callForm = (argument.name.empty() ? std::string("outputType") : argument.name) + "=" +
                        nativeCoverageDtypeName(outputTypeOfArgumentValue(argument, key.targetValue));
        cell.callFormIArgs = keyedIArgs;
      } else if (keyedCall) {
        // The free-dArg output call: the row's own iArgs, D_ARG(0) the key's target (COVERAGE_CALL_FORM_DARGS).
        cell.callForm = "outputDArg=" + nativeCoverageDtypeName(key.target);
        cell.callFormIArgs = keyedIArgs;
      }
      if (key.outputDArg) cell.callFormDArgs = {key.target};
      if (sharesRowDefault) {
        std::lock_guard<std::mutex> lock(cache.mutex);
        const auto set = cache.cellsByFingerprint.find(fingerprint);
        if (set != cache.cellsByFingerprint.end()) set->second.emplace(defaultKey, cell);
      }
      if (sharesRowDefault && !rowSweep) return cell;
    }
    if (rowSweep && spec != nullptr && cell.row.verdict != LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION) {
      const auto defaultSample = cellSamples.find(std::make_pair(spec->name, dtype));
      const std::vector<CallForm> forms =
          callFormsOf(spec, defaultSample == cellSamples.end() ? nullptr : &defaultSample->second);
      const DeviceProfile sampleDevice;
      const auto rankOf = [](const LaneCoverageRow& row) {
        return row.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION ? 2
               : row.verdict == LaneCoverageVerdict::SUPPLY               ? 1
                                                                          : 0;
      };
      std::string unbuilt;  // forms whose sample could not be built, stated in the cell
      // A translation under any call form counts, including a form whose verdict does not replace the cell.
      CellMapping mappingOverForms = cell.centralProgram.mapping;
      for (const CallForm& form : forms) {
        bool nativeAccepts = false;
        SlotDescriptor sample;
        // A form of a keyed cell is that cell's call in the form: the key's output-type iArg or D_ARG(0) is kept.
        std::vector<IArgParamSpec> formIArgs = form.iArgDefaults;
        if (keyedArgumentCall)
          formIArgs[static_cast<size_t>(key.typeArgument)].defaultValue = key.targetValue;
        try {
          sample = describeRowSampleWithOperandType(censusCallRow(*spec, formIArgs), dtype, sampleDevice, keyedType,
                                                    nativeAccepts);
        } catch (const std::exception& e) {
          unbuilt += " [call form " + form.name + " could not be built: " + e.what() + "]";
          continue;
        }
        if (!nativeAccepts) continue;  // native does not accept this call: not a form of the row
        std::map<std::pair<std::string, DataType>, SlotDescriptor> formSamples;
        formSamples.emplace(std::make_pair(spec->name, dtype), std::move(sample));
        CachedCoverageCell alternative;
        std::ostringstream formProfile;
        alternative.row = engineLaneCoverage(lane, profiles, spec, dtype, dtypeName, formSamples,
                                             alternative.production, identity, &formProfile,
                                             alternative.centralProgram, &alternative.probe,
                                             &alternative.profileDefects);
        alternative.perProfile = formProfile.str();
        mappingOverForms = combineCellMapping(mappingOverForms, alternative.centralProgram.mapping);
        // A form native accepts that a profile admitted and then failed to emit is a defect of this cell whether or not
        // the form decides it.
        for (ProfileEmissionDefect& defect : alternative.profileDefects) {
          defect.callForm = form.name;
          cell.profileDefects.push_back(std::move(defect));
        }
        if (rankOf(alternative.row) <= rankOf(cell.row)) continue;
        const LaneCoverageRow defaultRow = cell.defaultForm;
        cell.row = alternative.row;
        cell.production = alternative.production;
        cell.perProfile = alternative.perProfile;
        cell.centralProgram = alternative.centralProgram;
        cell.probe = alternative.probe;
        cell.callForm = form.name;
        cell.callFormIArgs = formIArgs;
        cell.row.reason += " [admitted under call form " + form.name + "; the default call form is " +
                           laneCoverageVerdictName(defaultRow.verdict) + " " +
                           (defaultRow.cause.empty() ? std::string("UNSPECIFIED") : defaultRow.cause) + " " +
                           defaultRow.reason + "]";
        if (rankOf(cell.row) == 2) break;
      }
      cell.centralProgram.mapping = mappingOverForms;
      if (!unbuilt.empty()) cell.row.reason += unbuilt;
    }
    // The CONJUNCTION over a one-value operand's shapes. A one-value operand (FIRST_ELEMENT, a scalar-bound input) is
    // read at its element 0 whatever its shape, so the cell's call is made with either the rank-0 scalar its sample
    // holds or a whole tensor (simpo_loss_bp's gradOut [3], apply_sgd's lr). Admission is shape-dependent -- one
    // element of a multi-element operand is a strict-prefix READ (TensorLaneTable::prefixRejection) -- so a cell
    // probed at rank 0 alone promised an emission the whole call declined. How the conjunction is formed:
    // - The whole form is the cell's own call (the keyed row and D_ARG, the call form the sweep chose above) with its
    //   one-value operands presented whole (ProbeExtents::wholeOneValueOperands), probed over every profile.
    // - A whole form native refuses is no call of the cell. A row whose sample shapes are its own (sampleInputShapes,
    //   an INDIRECT row's index geometry) has no rank-0 form to widen.
    // - The cell takes the worse rank (central admission > native supply > the rest, a tie keeping the cell's own),
    //   its reason naming the form; production holds only when both forms have it.
    // Only the row sweep's cells conjoin; the identity sweep's cell stays the row's default call (it returned above).
    // Cost: every such row (the whole LEGACY_SCALAR / LEGACY_SCALAR_BOOL family among them, whose y
    // KernelSpecBuilder::legacy reads at its first element) is probed a second time.
    if (rowSweep && spec != nullptr && dtype != DataType::UNKNOWN && kernelCoverageHasOneValueOperands(*spec)) {
      const KernelSpec& callRow = censusCallRow(*spec, cell.callFormIArgs.empty() ? keyedIArgs : cell.callFormIArgs);
      ProbeExtents whole;
      whole.wholeOneValueOperands = true;
      whole.name = "whole_one_value";
      const std::vector<std::vector<LongType>> wholeShapes = kernelCoverageProbeInputShapes(&callRow, 0, whole);
      if (wholeShapes != kernelCoverageProbeInputShapes(&callRow, 0)) {
        const auto rankOfRow = [](const LaneCoverageRow& row) {
          return row.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION ? 2
                 : row.verdict == LaneCoverageVerdict::SUPPLY               ? 1
                                                                            : 0;
        };
        bool nativeAccepts = false;
        SlotDescriptor wholeSample;
        std::string unbuiltWhole;
        try {
          RowSampleInstance instance;
          nativeAccepts =
              buildRowSampleInstanceWithOperandType(callRow, dtype, DeviceProfile{}, whole, keyedType, instance);
          wholeSample = instance.descriptor;
        } catch (const std::exception& e) {
          unbuiltWhole = std::string(" [one-value operands probed whole could not be built: ") + e.what() + "]";
        }
        cell.oneValueWhole = nativeAccepts           ? OneValueWholeProbe::PROBED
                             : unbuiltWhole.empty() ? OneValueWholeProbe::NATIVE_REFUSED
                                                    : OneValueWholeProbe::UNBUILT;
        if (nativeAccepts) {
          std::map<std::pair<std::string, DataType>, SlotDescriptor> wholeSamples;
          wholeSamples.emplace(std::make_pair(spec->name, dtype), std::move(wholeSample));
          CachedCoverageCell wholeCell;
          std::ostringstream wholeProfile;
          wholeCell.row = engineLaneCoverage(lane, profiles, spec, dtype, dtypeName, wholeSamples, wholeCell.production,
                                             identity, &wholeProfile, wholeCell.centralProgram, &wholeCell.probe,
                                             &wholeCell.profileDefects);
          // The whole form is part of the cell's conjunction, so its per-profile defects are the cell's.
          for (ProfileEmissionDefect& defect : wholeCell.profileDefects) {
            defect.callForm = "one-value-whole";
            cell.profileDefects.push_back(std::move(defect));
          }
          if (rankOfRow(wholeCell.row) < rankOfRow(cell.row)) {
            std::string shapes;
            for (const auto& shape : wholeShapes) {
              shapes += shapes.empty() ? "[" : " [";
              for (size_t a = 0; a < shape.size(); ++a) shapes += (a == 0 ? "" : ",") + std::to_string(shape[a]);
              shapes += "]";
            }
            const LaneCoverageRow own = cell.row;
            cell.row.verdict = wholeCell.row.verdict;
            cell.row.cause = wholeCell.row.cause;
            cell.row.checkpoint = wholeCell.row.checkpoint;
            cell.row.routeCause = wholeCell.row.routeCause;
            cell.row.declinedFamily = wholeCell.row.declinedFamily;
            cell.row.route = wholeCell.row.route;
            cell.row.typedProbeVerified = wholeCell.row.typedProbeVerified;
            cell.row.runtimeClass = wholeCell.row.runtimeClass;
            cell.row.runtimeThrew = wholeCell.row.runtimeThrew;
            cell.row.reason = wholeCell.row.reason + kOneValueWholeDropped + ", inputs " + shapes +
                              "; the rank-0 sample is " + laneCoverageVerdictName(own.verdict) +
                              (own.cause.empty() ? std::string() : " " + own.cause) + ")";
            cell.production = cell.production && wholeCell.production;
          }
        }
        if (!unbuiltWhole.empty()) cell.row.reason += unbuiltWhole;
      }
    }
    // ADR-0141 (2026-11-27): the cell of a row that declares several RowGraphs is the CONJUNCTION of its own sample's
    // verdict and the verdict on every graph's declared call native accepts at this key. A lane admits such a row only
    // when it admits every call a graph is declared for, so the row's cell never stands for a call its lane declines.
    // How the conjunction is formed:
    // - Each graph's verdict is the census cell of its label "<row>@<selector>" (the cell forEachSweptCell visits),
    //   computed here under this cell's name suffix.
    // - The row's cell takes the worst rank: central admission > native supply > the rest, a tie keeping the row's
    //   own.
    // - Every graph below admission is named in the reason, and a drop clears `production`.
    // A graph whose call native refuses at this key is no call of the cell. Only the row sweep's own cell conjoins:
    // an alternative's cell is its one call, and the identity sweep's cell stays the row's default call (it returned
    // above).
    if (rowSweep && spec != nullptr && dtype != DataType::UNKNOWN) {
      static const std::vector<RowGraphAlternative> kNoGraphs;
      const std::string& rowName = spec->name;
      const bool namedByRow = name.size() >= rowName.size() && name.compare(0, rowName.size(), rowName) == 0;
      const std::string suffix = namedByRow ? name.substr(rowName.size()) : std::string();
      const bool ownCell = namedByRow && (suffix.empty() || suffix.rfind(kCheckableProfileSuffix, 0) == 0);
      const std::vector<RowGraphAlternative>& graphs = ownCell ? rowGraphAlternativesOf(*spec) : kNoGraphs;
      if (!graphs.empty()) {
        const auto rankOfRow = [](const LaneCoverageRow& row) {
          return row.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION ? 2
                 : row.verdict == LaneCoverageVerdict::SUPPLY               ? 1
                                                                            : 0;
        };
        const LaneCoverageRow own = cell.row;
        LaneCoverageRow worst;
        int worstRank = rankOfRow(own);
        bool dropped = false;
        std::string named;
        for (const RowGraphAlternative& graph : graphs) {
          const std::string label = rowName + "@" + graph.selector;
          std::string buildError;
          if (!rowGraphCallNativeAccepts(graph, key, buildError)) {
            if (!buildError.empty()) named += " [conjunction: " + label + " could not be built: " + buildError + "]";
            continue;
          }
          std::map<std::pair<std::string, DataType>, SlotDescriptor> graphSamples;
          const CachedCoverageCell graphCell = cachedEngineLaneCoverage(sweep, label + suffix, lane, profiles,
                                                                        &graph.row, key, graphSamples, nullptr);
          const int graphRank = rankOfRow(graphCell.row);
          if (graphRank == 2) continue;
          named += " [conjunction: " + label + " " + laneCoverageVerdictName(graphCell.row.verdict) + " " +
                   (graphCell.row.cause.empty() ? std::string("UNSPECIFIED") : graphCell.row.cause) + " " +
                   graphCell.row.reason + "]";
          if (graphRank < worstRank) {
            worstRank = graphRank;
            worst = graphCell.row;
            dropped = true;
          }
        }
        if (dropped) {
          cell.row.verdict = worst.verdict;
          cell.row.cause = worst.cause;
          cell.row.checkpoint = worst.checkpoint;
          cell.row.routeCause = worst.routeCause;
          cell.row.declinedFamily = worst.declinedFamily;
          cell.row.runtimeClass = worst.runtimeClass;
          cell.row.runtimeThrew = worst.runtimeThrew;
          cell.row.reason = std::string("a declared RowGraph call of the row is not admitted; the row's own sample is ") +
                            laneCoverageVerdictName(own.verdict) + " " +
                            (own.cause.empty() ? std::string("-") : own.cause) + " " + own.reason;
          cell.production = false;
        }
        cell.row.reason += named;
      }
    }
  }
  std::lock_guard<std::mutex> lock(cache.mutex);
  const auto set = cache.cellsByFingerprint.find(fingerprint);
  if (set != cache.cellsByFingerprint.end()) set->second.emplace(cellKey, cell);
  return cell;
}

// One structured KernelLaneCoverageCell from a sweep's (engine, dtype) and the LaneCoverageRow
// cachedEngineLaneCoverage already resolved for it -- the single place that applies the
// "COVERAGE <engine> <row> <dtype> <verdict> [<cause> [<detail>]]" line's cause/detail gating
// (KernelLaneCoverage.h's KernelLaneCoverageCell doc comment): `cause` is "" for
// CENTRAL_TYPED_ADMISSION, else row.cause or "UNSPECIFIED" when row.cause is empty; `detail` is
// row.reason for DECLINE/NATIVE_DEFERRED/DEVICE_BUILD_UNVERIFIED only. Both
// appendKernelLaneCoverageCellLine (text) and NativeOps_dsp_shared.cpp's
// kernelSpecCoverageCensusReport (JSON) render from a cell this function built -- neither
// re-derives the gating.
KernelLaneCoverageCell makeKernelLaneCoverageCell(const std::string& engine, const CoverageKey& key,
                                                   const LaneCoverageRow& row) {
  KernelLaneCoverageCell cell;
  cell.engine = engine;
  cell.row = row.rowName;
  cell.dtypeShortName = row.dtypeName;
  cell.dtype = key.base;
  cell.targetDtype = key.target;
  cell.untargetedCall = key.typeArgument < 0 && !key.outputDArg;
  cell.verdict = row.verdict;
  // A CENTRAL_TYPED_ADMISSION cell has no rejection cause; its cause is empty
  // unless the lane annotated it (kScopeExcludedCausePrefix: admitted, but
  // outside the lane's default compile scope). The text line, the JSON census
  // report and the native-lane export all render this same row.cause.
  if (row.verdict != LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION)
    cell.cause = row.cause.empty() ? "UNSPECIFIED" : row.cause;
  else
    cell.cause = row.cause;
  if (row.verdict == LaneCoverageVerdict::DECLINE || row.verdict == LaneCoverageVerdict::NATIVE_DEFERRED ||
      row.verdict == LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED) {
    cell.detail = row.reason;
    while (!cell.detail.empty() &&
           (cell.detail.back() == ' ' || cell.detail.back() == '\t' || cell.detail.back() == '\r' ||
            cell.detail.back() == '\n')) {
      cell.detail.pop_back();
    }
  }
  cell.checkpoint = row.checkpoint;
  cell.routeCause = row.routeCause;
  cell.declinedFamily = row.declinedFamily;
  cell.reason = row.reason;
  return cell;
}

// Appends `cell` as "<record> <engine> <row> <dtype> <verdict> [<cause> [<detail>]]". The cause/detail
// tokens are gated on `cell.verdict`, not on whether the resolved strings happen to be empty: a
// DECLINE-family verdict always writes " " + detail, trailing space and all when the reason is empty.
// Every cell record (a registered lane's COVERAGE line, a checkable lane's COVERAGE_CHECKABLE_CELL
// line) is written here, so the two record kinds cannot spell a cell differently.
void appendCoverageCellRecord(std::ostringstream& out, const char* record, const KernelLaneCoverageCell& cell) {
  out << record << " " << cell.engine << " " << cell.row << " " << cell.dtypeShortName << " "
      << laneCoverageVerdictName(cell.verdict);
  if (cell.verdict != LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION || !cell.cause.empty()) out << " " << cell.cause;
  if (cell.verdict == LaneCoverageVerdict::DECLINE || cell.verdict == LaneCoverageVerdict::NATIVE_DEFERRED ||
      cell.verdict == LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED)
    out << " " << cell.detail;
  out << "\n";
}

// Appends `cell`'s "COVERAGE ..." line.
void appendKernelLaneCoverageCellLine(std::ostringstream& out, const KernelLaneCoverageCell& cell) {
  appendCoverageCellRecord(out, "COVERAGE", cell);
}

// Whether admission reached a lane program for one swept cell, written after
// the cell's COVERAGE (or COVERAGE_CHECKABLE_CELL) line:
//   COVERAGE_CELL_MAPPING <engine> <row> <dtype> MAPPED|UNMAPPED|UNKNOWN
// The cell's own fact behind COVERAGE_ROW's mapped=/unknown= tallies
// (cellMappingOf over admission's typed RouteCause, combined over profiles and
// call forms). A backend's possible (op, dtype) pairs are its MAPPED cells. The
// line does not start with "COVERAGE ", so no cell-line reader takes it for one.
void appendCellMappingLine(std::ostringstream& out, const KernelLaneCoverageCell& cell, CellMapping mapping) {
  out << "COVERAGE_CELL_MAPPING " << cell.engine << " " << cell.row << " " << cell.dtypeShortName << " "
      << cellMappingName(mapping) << "\n";
}

// The admission checkpoint that decided one swept cell the lane did not admit, written after the cell's COVERAGE
// (or COVERAGE_CHECKABLE_CELL) line:
//   COVERAGE_CELL_REASON <engine> <row> <dtype> checkpoint=<CoverageCheckpoint> routeCause=<RouteCause|->
//       family=<RowProgramKind|-> <reason>
// `reason` is the cell's whole reason, a SUPPLY cell's included (the COVERAGE line writes no detail for SUPPLY).
// An admitted cell writes no line. A non-admitted cell whose producer set no checkpoint is a census defect: the
// line refuses it rather than write a checkpoint nobody decided.
void appendCellReasonLine(std::ostringstream& out, const KernelLaneCoverageCell& cell) {
  if (cell.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION) return;
  if (cell.checkpoint == CoverageCheckpoint::UNSET || cell.checkpoint == CoverageCheckpoint::ADMITTED) {
    const std::string message = "COVERAGE_CELL_REASON: " + cell.engine + " " + cell.row + " " + cell.dtypeShortName +
                                " is " + laneCoverageVerdictName(cell.verdict) + " with checkpoint " +
                                coverageCheckpointName(cell.checkpoint);
    THROW_EXCEPTION(message.c_str());
  }
  out << "COVERAGE_CELL_REASON " << cell.engine << " " << cell.row << " " << cell.dtypeShortName
      << " checkpoint=" << coverageCheckpointName(cell.checkpoint)
      << " routeCause=" << (cell.routeCause == RouteCause::NONE ? "-" : routeCauseName(cell.routeCause))
      << " family=" << (cell.declinedFamily.empty() ? std::string("-") : cell.declinedFamily) << " " << cell.reason
      << "\n";
}

// The call a cell's verdict is about when it is not the row's default call (callFormsOf), written after
// the cell's own COVERAGE line, one line per such cell:
//   COVERAGE_CALL_FORM <engine> <row> <dtype> <form> <iArgIndex>=<value> [<iArgIndex>=<value> ...]
// The iArgs are the form's complete list in iArgDefaults order: the values the admitted sample was built
// from. The verdict is about that call. A harness that issues the row's default call instead
// (COVERAGE_BUILD_IARG) runs one this cell's lane may decline, and proves nothing about the cell.
// A call that passes DArgs of its own (a free-dArg output key) is followed by one more line, under the same
// record name with "_DARGS" appended:
//   COVERAGE_CALL_FORM_DARGS <engine> <row> <dtype> <dtypeCode> [<dtypeCode> ...]   D_ARG(0), D_ARG(1), ...
struct CellCallForm {
  std::string name;
  std::vector<IArgParamSpec> iArgs;
  std::vector<DataType> dArgs;
};
using CellCallForms = std::map<std::string, CellCallForm>;
// Each selected cell's CellMapping, keyed by callFormKey: the reading a KernelLaneCoverageCell does not carry.
using CellMappings = std::map<std::string, CellMapping>;

std::string callFormKey(const std::string& engine, const std::string& row, const std::string& dtypeName) {
  return engine + '\x1f' + row + '\x1f' + dtypeName;
}

std::string callFormLine(const std::string& engine, const std::string& row, const std::string& dtypeName,
                         const CellCallForm& form, const char* record = "COVERAGE_CALL_FORM") {
  std::ostringstream line;
  line << record << " " << engine << " " << row << " " << dtypeName << " " << form.name;
  for (const IArgParamSpec& argument : form.iArgs) line << " " << argument.iArgIndex << "=" << argument.defaultValue;
  line << "\n";
  if (!form.dArgs.empty()) {
    line << record << "_DARGS " << engine << " " << row << " " << dtypeName;
    for (DataType type : form.dArgs) line << " " << nativeCoverageDtypeName(type);
    line << "\n";
  }
  return line.str();
}

// ADR-0194: a row's alternative extent sets (KernelSpec::alternativeSampleInputShapes) are swept beside its own sample
// by every census walk, through forEachSweptCell below. A set is never a row of its own: its cells are
// COVERAGE_EXTENT_CELL records (COVERAGE_CHECKABLE_EXTENT_CELL for a checkable lane's projection), spelled as COVERAGE
// cells, which no COVERAGE / COVERAGE_ROW / decode-critical reader takes for a row's cells; the ledger folds them into
// their row's state (coverage_ledger.py fold_extent_sets).

// The census row token of `row`'s alternative extent set `alternative`: "<row>@alt<i>".
std::string extentSetLabel(const std::string& row, size_t alternative) {
  return row + "@alt" + std::to_string(alternative);
}

// One alternative call of a row the census sweeps beside the row's own sample: an alternative extent set (selector
// "alt<i>", the row's op at that set's operand shapes) or a row-derived call form (selector "form<name>"). Its census
// row token is "<row>@<selector>". `callRow` is the row as that call issues it, a registered program (ADR-0194
// section 6d R-1: an extent set's row interned under "<row identity>|extentSet:<i>", a RowGraph's registered where
// rowGraphAlternativesOf holds it); `samples` is the alternative's own
// (row, dtype) sample map, since a walk's `samples` is keyed by the row's name (centralLaneCoverage files a sample under
// (spec->name, dtype)) and an alternative's sample cannot share it. When `forcesCallForm`, `callForm` is the call every
// cell of the alternative is about (its COVERAGE_EXTENT_CALL_FORM), whatever form the lane's verdict was decided at.
// A RowGraph of a row that declares several (selector rowGraphSelector's "graph...", ADR-0141) is a third kind: when the
// graph declares its own iArgs (`statesIArgs`) a cell that no other call form decided records them as call form "graph".
struct SweptAlternative {
  std::string selector;
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  bool forcesCallForm = false;
  CellCallForm callForm;
  const KernelSpec* callRow = nullptr;
  bool statesIArgs = false;
};

// Every alternative the census sweeps of `spec`, in sweep order: its alternative extent sets
// (KernelSpec::alternativeSampleInputShapes, ADR-0194), then, for a row that declares several RowGraphs, each of them
// (rowGraphAlternativesOf, ADR-0141). The one place an alternative kind is derived.
std::vector<SweptAlternative> sweptAlternativesOf(const KernelSpec& spec) {
  std::vector<SweptAlternative> alternatives;
  for (size_t a = 0; a < spec.alternativeSampleInputShapes.size(); ++a) {
    SweptAlternative alternative;
    alternative.selector = "alt" + std::to_string(a);
    alternative.callRow =
        internProgramSpec(programIdentityName(&spec) + "|extentSet:" + std::to_string(a), alternativeSampleRow(spec, a));
    alternative.statesIArgs = a < spec.alternativeSampleIArgs.size() && !spec.alternativeSampleIArgs[a].empty();
    alternatives.push_back(std::move(alternative));
  }
  for (const RowGraphAlternative& graph : rowGraphAlternativesOf(spec)) {
    SweptAlternative alternative;
    alternative.selector = graph.selector;
    alternative.callRow = &graph.row;
    alternative.statesIArgs = graph.statesIArgs;
    alternatives.push_back(std::move(alternative));
  }
  return alternatives;
}

// Each row's swept alternatives as one census walk sweeps them (sweptAlternativesOf). Built once per walk and shared by
// every lane of that walk, as `samples` is; a row's alternatives are built together and never resized, so an
// alternative's row and sample map stay where they are.
class ExtentSetSamples {
 public:
  std::vector<SweptAlternative>& of(const KernelSpec* spec) {
    const auto found = sets_.find(spec->name);
    if (found != sets_.end()) return found->second;
    return sets_.emplace(spec->name, sweptAlternativesOf(*spec)).first->second;
  }

 private:
  std::map<std::string, std::vector<SweptAlternative>> sets_;
};

// Every cell the census sweeps of `spec` on `lane`: each coverage key at the row's own sample (row token spec->name,
// `alternative` -1), then, when `extentSetsToo`, at each swept alternative (row token "<row>@<selector>",
// `alternative` its index in sweptAlternativesOf). `visit(alternative, key, cell)` sees every one. Each census walk
// visits its cells through this one function, so every walk sweeps the same alternatives.
//
// "<row>@<selector>" names an alternative's cell in the census verdict cache (cachedEngineLaneCoverage) and in its
// records, and nothing else. Admission depends on the call, so an alternative's verdict is cached apart from the row's
// own sample's. The alternative's SlotDescriptor is described from the alternative's row, which names the row's own
// op, so the label never reaches a dispatch, an emission probe key, a segment key or a compiled artifact's identity
// (ADR-0194 section 6: an artifact's identity holds no extent, nor any name standing for one). `nameSuffix` follows
// every cache name (a checkable lane's profile set).
template <typename Visit>
void forEachSweptCell(const RegisteredLaneTables& lane, const std::vector<DeviceProfile>& profiles,
                      const KernelSpec* spec, std::map<std::pair<std::string, DataType>, SlotDescriptor>& samples,
                      ExtentSetSamples& extentSets, const std::string& nameSuffix, bool extentSetsToo, Visit&& visit) {
  const std::vector<CoverageKey> keys = rowCoverageKeys(spec);
  for (const CoverageKey& key : keys)
    visit(-1, key, cachedEngineLaneCoverage("row", spec->name + nameSuffix, lane, profiles, spec, key, samples, nullptr));
  if (!extentSetsToo) return;
  std::vector<SweptAlternative>& alternatives = extentSets.of(spec);
  for (size_t a = 0; a < alternatives.size(); ++a) {
    SweptAlternative& alternative = alternatives[a];
    const std::string label = spec->name + "@" + alternative.selector;
    for (const CoverageKey& key : keys) {
      const KernelSpec& alternativeRow = *alternative.callRow;
      CachedCoverageCell cell = cachedEngineLaneCoverage("row", label + nameSuffix, lane, profiles, &alternativeRow,
                                                         key, alternative.samples, nullptr);
      cell.row.rowName = label;
      if (alternative.forcesCallForm) {
        cell.callForm = alternative.callForm.name;
        cell.callFormIArgs = alternative.callForm.iArgs;
      } else if (alternative.statesIArgs && cell.callForm.empty()) {
        // A RowGraph's own iArgs (RowGraph::sampleIArgs) or an alternative extent set's alternativeSampleIArgs are
        // part of its declared call, so its cells record them as call form "graph" / "alt" and a harness issues that
        // call. A keyed or call-form-won cell already records them: its call is built from the alternative's row.
        cell.callForm = alternative.selector.rfind("alt", 0) == 0 ? "alt" : "graph";
        cell.callFormIArgs = alternativeRow.iArgDefaults;
      }
      visit(static_cast<int>(a), key, cell);
    }
  }
}

// An alternative extent set's cell (forEachSweptCell): its `record` line, spelled and gated as a COVERAGE cell
// (appendCoverageCellRecord) with the set's label as its row token, then, when `callFormRecord` is given and a
// non-default call form decided the cell, that call form under the same label, so a parity harness issues the call
// the set's verdict is about.
void appendExtentSetCellLines(std::ostringstream& out, const std::string& engine, const CoverageKey& key,
                              const CachedCoverageCell& cell, const char* record, const char* callFormRecord) {
  appendCoverageCellRecord(out, record, makeKernelLaneCoverageCell(engine, key, cell.row));
  if (callFormRecord != nullptr && !cell.callForm.empty())
    out << callFormLine(engine, cell.row.rowName, cell.row.dtypeName,
                        CellCallForm{cell.callForm, cell.callFormIArgs, cell.callFormDArgs}, callFormRecord);
}

// collectKernelLaneCoverageCells(rows), also recording the call form of every cell a non-default form won.
// Defined below, in this same unnamed namespace (a later block of it), next to the public overload it backs.
// `extentCells`, when non-null, receives every alternative extent set's cell (row token "<row>@alt<i>"); null sweeps
// the rows' own samples only. `profileLines`, when non-null, receives each own cell's COVERAGE_PROFILE lines (the cached
// per-profile text the whole report writes for the cell), keyed by callFormKey. `engines`, when non-null and non-empty,
// names the registered lanes swept (ADR-0202): every other lane is skipped before it is asked, and a name that is not a
// registered lane THROWs.
using CellProfiles = std::map<std::string, std::string>;
std::vector<KernelLaneCoverageCell> collectCoverageCells(const std::set<std::string>& rows,
                                                         CellCallForms* callForms, CellMappings* mappings,
                                                         std::vector<KernelLaneCoverageCell>* extentCells,
                                                         CellProfiles* profileLines = nullptr,
                                                         const std::set<std::string>* engines = nullptr);

// Row-level coverage (ADR-0168 section 8): a lane covers a row when it compiles
// some call of it. The native descriptor is the only dtype list and a call the
// lane does not take runs on the native op, so the dtype cells are evidence for
// this one answer, not a list of gaps.
//   COVERAGE_ROW <engine> <row> <state> compiled=<n> nativeRegion=<n> dtypes=<n> mapped=<n> unknown=<n>
//     mapped / unknown: the dtype cells whose CellMapping is MAPPED / UNKNOWN (the lane has a translation
//     of the row: the backend's "ops possible" when mapped > 0, whatever the state)
//     IMPLEMENTED         some dtype cell is a CENTRAL_TYPED_ADMISSION
//     NATIVE_REGION       none is, and the lane runs the row's native op as a native region (SUPPLY)
//     DEVICE_UNVERIFIED   none of the above, and a cell needs the lane's device to build
//     NATIVE_DEFERRED     every cell is NATIVE_DEFERRED (a plan mechanism or an opaque-native op)
//     NATIVE              the native op runs every call
//   COVERAGE_ROW_TOTAL <engine> rows=<n> implemented=<n> nativeRegion=<n> deviceUnverified=<n>
//       nativeDeferred=<n> native=<n>
// compiled= and implemented= count CENTRAL_TYPED_ADMISSION alone. A SUPPLY cell is the native op running as a
// native region, never admission: nativeRegion= counts it apart, in the cell tally and in the row state.
// Neither line starts with "COVERAGE ", so a cell-line reader never sees them.
struct RowCoverageTally {
  size_t cells = 0;
  size_t compiled = 0;
  size_t nativeRegion = 0;
  size_t deviceUnverified = 0;
  size_t nativeDeferred = 0;
  size_t mapped = 0;
  size_t unknown = 0;
};

// Counts one dtype cell by its verdict.
void tallyRowCoverageVerdict(RowCoverageTally& tally, LaneCoverageVerdict verdict) {
  ++tally.cells;
  switch (verdict) {
    case LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION: ++tally.compiled; break;
    case LaneCoverageVerdict::SUPPLY: ++tally.nativeRegion; break;
    case LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED: ++tally.deviceUnverified; break;
    case LaneCoverageVerdict::NATIVE_DEFERRED: ++tally.nativeDeferred; break;
    default: break;
  }
}

void tallyRowCoverage(RowCoverageTally& tally, LaneCoverageVerdict verdict, CellMapping mapping) {
  tallyRowCoverageVerdict(tally, verdict);
  if (mapping == CellMapping::MAPPED) ++tally.mapped;
  if (mapping == CellMapping::UNKNOWN) ++tally.unknown;
}

struct RowCoverageTotals {
  size_t rows = 0;
  size_t implemented = 0;
  size_t nativeRegion = 0;
  size_t deviceUnverified = 0;
  size_t nativeDeferred = 0;
  size_t native = 0;
};

enum class RowCoverageState : uint8_t { IMPLEMENTED, NATIVE_REGION, DEVICE_UNVERIFIED, NATIVE_DEFERRED, NATIVE };

// The one rule that turns a row's dtype cells on one lane into its COVERAGE_ROW state (the list above). The
// decode-critical summary applies it to its member rows, so the two reports never state a row differently. A tally with
// no cell has no state: callers skip it.
RowCoverageState rowCoverageState(const RowCoverageTally& tally) {
  if (tally.compiled > 0) return RowCoverageState::IMPLEMENTED;
  if (tally.nativeRegion > 0) return RowCoverageState::NATIVE_REGION;
  if (tally.deviceUnverified > 0) return RowCoverageState::DEVICE_UNVERIFIED;
  if (tally.nativeDeferred == tally.cells) return RowCoverageState::NATIVE_DEFERRED;
  return RowCoverageState::NATIVE;
}

const char* rowCoverageStateName(RowCoverageState state) {
  switch (state) {
    case RowCoverageState::IMPLEMENTED: return "IMPLEMENTED";
    case RowCoverageState::NATIVE_REGION: return "NATIVE_REGION";
    case RowCoverageState::DEVICE_UNVERIFIED: return "DEVICE_UNVERIFIED";
    case RowCoverageState::NATIVE_DEFERRED: return "NATIVE_DEFERRED";
    case RowCoverageState::NATIVE: return "NATIVE";
  }
  return "NATIVE";
}

// Adds one row, under its state, to a lane's totals.
void addRowCoverageState(RowCoverageTotals& totals, RowCoverageState state) {
  ++totals.rows;
  switch (state) {
    case RowCoverageState::IMPLEMENTED: ++totals.implemented; break;
    case RowCoverageState::NATIVE_REGION: ++totals.nativeRegion; break;
    case RowCoverageState::DEVICE_UNVERIFIED: ++totals.deviceUnverified; break;
    case RowCoverageState::NATIVE_DEFERRED: ++totals.nativeDeferred; break;
    case RowCoverageState::NATIVE: ++totals.native; break;
  }
}

// Appends the row's COVERAGE_ROW line and adds it to `totals`. A row with no
// swept dtype cell has no line.
void appendRowCoverageLine(std::ostringstream& out, const std::string& engine, const std::string& row,
                           const RowCoverageTally& tally, RowCoverageTotals& totals) {
  if (tally.cells == 0) return;
  const RowCoverageState state = rowCoverageState(tally);
  addRowCoverageState(totals, state);
  out << "COVERAGE_ROW " << engine << " " << row << " " << rowCoverageStateName(state) << " compiled=" << tally.compiled
      << " nativeRegion=" << tally.nativeRegion << " dtypes=" << tally.cells << " mapped=" << tally.mapped
      << " unknown=" << tally.unknown << "\n";
}

// The one-value conjunction over one lane's swept cells (cachedEngineLaneCoverage), written after the lane's
// COVERAGE_ROW_TOTAL:
//   COVERAGE_ONE_VALUE_WHOLE <engine> cells=<n> probed=<n> refused=<n> unbuilt=<n> dropped=<n>
//       extentCells=<n> extentProbed=<n> extentRefused=<n> extentUnbuilt=<n> extentDropped=<n>
// cells= counts the row samples' own cells (each has a COVERAGE or COVERAGE_CHECKABLE_CELL line); the extent fields
// count the alternative extent sets' cells (COVERAGE_EXTENT_CELL, COVERAGE_CHECKABLE_EXTENT_CELL) the same way.
// - probed= counts cells whose whole one-value form was swept on the lane: the second probe the conjunction costs, so
//   probed / cells is its share of the lane's probes.
// - refused= counts whole forms native refused (no call of the cell), unbuilt= those that could not be built.
// - dropped= counts cells whose final reason carries kOneValueWholeDropped. Each is below admission, so each has
//   exactly one COVERAGE_CELL_REASON line carrying it. A row's cell also carries it when a RowGraph call's own cell did
//   and the RowGraph conjunction named that cell, so dropped= is not a subset of probed=.
// The counts describe the cells the report read: a cell the cache served keeps the outcome it was computed with. The
// line does not start with "COVERAGE ", so a cell-line reader never sees it.
struct OneValueWholeTally {
  size_t cells = 0;
  size_t probed = 0;
  size_t refused = 0;
  size_t unbuilt = 0;
  size_t dropped = 0;
};

void tallyOneValueWhole(OneValueWholeTally& tally, const CachedCoverageCell& cell) {
  ++tally.cells;
  switch (cell.oneValueWhole) {
    case OneValueWholeProbe::PROBED: ++tally.probed; break;
    case OneValueWholeProbe::NATIVE_REFUSED: ++tally.refused; break;
    case OneValueWholeProbe::UNBUILT: ++tally.unbuilt; break;
    case OneValueWholeProbe::NONE: break;
  }
  if (cell.row.reason.find(kOneValueWholeDropped) != std::string::npos) ++tally.dropped;
}

void appendOneValueWholeLine(std::ostringstream& out, const std::string& engine, const OneValueWholeTally& own,
                             const OneValueWholeTally& extent) {
  out << "COVERAGE_ONE_VALUE_WHOLE " << engine << " cells=" << own.cells << " probed=" << own.probed
      << " refused=" << own.refused << " unbuilt=" << own.unbuilt << " dropped=" << own.dropped
      << " extentCells=" << extent.cells << " extentProbed=" << extent.probed << " extentRefused=" << extent.refused
      << " extentUnbuilt=" << extent.unbuilt << " extentDropped=" << extent.dropped << "\n";
}

void appendRowCoverageTotalLine(std::ostringstream& out, const std::string& engine, const RowCoverageTotals& totals) {
  out << "COVERAGE_ROW_TOTAL " << engine << " rows=" << totals.rows << " implemented=" << totals.implemented
      << " nativeRegion=" << totals.nativeRegion << " deviceUnverified=" << totals.deviceUnverified
      << " nativeDeferred=" << totals.nativeDeferred << " native=" << totals.native << "\n";
}

// The decode-critical op set's census (DecodeCriticalOps.h grammar): the set resolved against the registry and, over the
// member rows' cells, per lane and dtype how many cells are admitted / supplied / native / deferred / unverified, and
// per lane how many member rows are in each COVERAGE_ROW state. admitted is CENTRAL_TYPED_ADMISSION alone.
struct DecodeCriticalDtypeCounts {
  std::string dtype;
  size_t cells = 0;
  size_t admitted = 0;
  size_t supplied = 0;
  size_t deferred = 0;
  size_t unverified = 0;
  // The lane declines the cell and the native op runs it.
  size_t native() const { return cells - admitted - supplied - deferred - unverified; }
};

struct DecodeCriticalLaneCounts {
  std::string lane;
  std::vector<DecodeCriticalDtypeCounts> dtypes;  // in the order the cells name them
  RowCoverageTotals rows;                         // member rows with a cell on the lane, by COVERAGE_ROW state
  size_t unswept = 0;                             // member rows the lane swept no cell of
};

struct DecodeCriticalCoverage {
  std::vector<DecodeCriticalMember> members;
  std::vector<DecodeCriticalLaneCounts> lanes;
  size_t withRow = 0;
  size_t noRow = 0;
  size_t alias = 0;
  size_t measured = 0;
  size_t derived = 0;
  size_t conditional = 0;
  size_t problems = 0;
};

DecodeCriticalCoverage computeDecodeCriticalCoverage() {
  DecodeCriticalCoverage coverage;
  coverage.members = resolveDecodeCriticalSet();
  coverage.problems = decodeCriticalSetProblems().size();
  std::set<std::string> rows;
  for (const DecodeCriticalMember& member : coverage.members) {
    switch (member.op->evidence) {
      case DecodeCriticalEvidence::MEASURED: ++coverage.measured; break;
      case DecodeCriticalEvidence::DERIVED: ++coverage.derived; break;
      case DecodeCriticalEvidence::CONDITIONAL: ++coverage.conditional; break;
    }
    switch (member.status) {
      case DecodeCriticalRowStatus::ROW:
        ++coverage.withRow;
        rows.insert(member.row->name);
        break;
      case DecodeCriticalRowStatus::NO_ROW: ++coverage.noRow; break;
      case DecodeCriticalRowStatus::ALIAS: ++coverage.alias; break;
    }
  }
  if (rows.empty()) return coverage;

  // The member rows' cells: the cell cache answers after any sweep. One tally per (lane, member row) beside the
  // per-dtype counts, lanes in the order the cells name them.
  std::vector<std::map<std::string, RowCoverageTally>> rowTallies;  // parallel to coverage.lanes
  for (const KernelLaneCoverageCell& cell : collectKernelLaneCoverageCells(rows)) {
    size_t laneIndex = coverage.lanes.size();
    for (size_t i = 0; i < coverage.lanes.size(); ++i) {
      if (coverage.lanes[i].lane == cell.engine) {
        laneIndex = i;
        break;
      }
    }
    if (laneIndex == coverage.lanes.size()) {
      coverage.lanes.push_back(DecodeCriticalLaneCounts());
      coverage.lanes.back().lane = cell.engine;
      rowTallies.push_back(std::map<std::string, RowCoverageTally>());
    }
    DecodeCriticalLaneCounts& lane = coverage.lanes[laneIndex];
    // A keyed cell (cast F32>I64) is counted under its swept dtype: the summary's columns are the swept
    // dtypes, and every (dtype, target) pair of a keyed member is one more cell of its dtype's column.
    const std::string column =
        cell.targetDtype == DataType::UNKNOWN ? cell.dtypeShortName : nativeCoverageDtypeName(cell.dtype);
    size_t dtypeIndex = lane.dtypes.size();
    for (size_t i = 0; i < lane.dtypes.size(); ++i) {
      if (lane.dtypes[i].dtype == column) {
        dtypeIndex = i;
        break;
      }
    }
    if (dtypeIndex == lane.dtypes.size()) {
      lane.dtypes.push_back(DecodeCriticalDtypeCounts());
      lane.dtypes.back().dtype = column;
    }
    DecodeCriticalDtypeCounts& counts = lane.dtypes[dtypeIndex];
    ++counts.cells;
    switch (cell.verdict) {
      case LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION: ++counts.admitted; break;
      case LaneCoverageVerdict::SUPPLY: ++counts.supplied; break;
      case LaneCoverageVerdict::NATIVE_DEFERRED: ++counts.deferred; break;
      case LaneCoverageVerdict::DEVICE_BUILD_UNVERIFIED: ++counts.unverified; break;
      default: break;
    }
    tallyRowCoverageVerdict(rowTallies[laneIndex][cell.row], cell.verdict);
  }
  for (size_t i = 0; i < coverage.lanes.size(); ++i) {
    DecodeCriticalLaneCounts& lane = coverage.lanes[i];
    for (const DecodeCriticalMember& member : coverage.members) {
      if (member.status != DecodeCriticalRowStatus::ROW) continue;
      const auto tally = rowTallies[i].find(member.row->name);
      if (tally == rowTallies[i].end() || tally->second.cells == 0)
        ++lane.unswept;
      else
        addRowCoverageState(lane.rows, rowCoverageState(tally->second));
    }
  }
  return coverage;
}

// A member with no row is an open gap, never a design choice (ADR-0184 decisions 3 and 4). OP_TRAIT_NATIVE_HOST_LOOP is
// a generic escape hatch that set_seed, get_seed, random_crop and the list ops carry too, so it says nothing about
// whether a lane program can describe the op. The report states only whether a declarable op answers to the name.
bool declarableOpAnswersTo(const std::string& name) {
  return ops::OpRegistrator::getInstance().getOperation(name.c_str()) != nullptr;
}

// COVERAGE_DECODE_CRITICAL: one marker per member row of `selection` (every member row when it is empty), in the table's
// order. A member without a row has no cell and no marker; the summary block names it.
void appendDecodeCriticalMarkerLines(std::ostringstream& out, const std::set<std::string>& selection) {
  for (const DecodeCriticalMember& member : resolveDecodeCriticalSet()) {
    if (member.status != DecodeCriticalRowStatus::ROW) continue;
    if (!selection.empty() && selection.count(member.row->name) == 0) continue;
    out << "COVERAGE_DECODE_CRITICAL " << member.row->name << " " << decodeCriticalMarkerFields(*member.op) << "\n";
  }
}

// COVERAGE_DECODE_CRITICAL_SET .. COVERAGE_DECODE_CRITICAL_END.
void appendDecodeCriticalSummary(std::ostringstream& out, const DecodeCriticalCoverage& coverage) {
  out << "COVERAGE_DECODE_CRITICAL_SET members=" << coverage.members.size() << " rows=" << coverage.withRow
      << " noRow=" << coverage.noRow << " alias=" << coverage.alias << " measured=" << coverage.measured
      << " derived=" << coverage.derived << " conditional=" << coverage.conditional
      << " problems=" << coverage.problems << "\n";
  for (const DecodeCriticalMember& member : coverage.members) {
    if (member.status == DecodeCriticalRowStatus::ALIAS) {
      out << "COVERAGE_DECODE_CRITICAL_ALIAS " << member.op->row << " rowName=" << member.aliasOf << "\n";
    } else if (member.status == DecodeCriticalRowStatus::NO_ROW) {
      out << "COVERAGE_DECODE_CRITICAL_NO_ROW " << member.op->row << " reason=NO_KERNELSPEC_ROW declarable="
          << (declarableOpAnswersTo(member.op->row) ? "yes" : "no") << " " << decodeCriticalMarkerFields(*member.op)
          << "\n";
    }
  }
  for (const DecodeCriticalLaneCounts& lane : coverage.lanes) {
    for (const DecodeCriticalDtypeCounts& counts : lane.dtypes)
      out << "COVERAGE_DECODE_CRITICAL_LANE " << lane.lane << " " << counts.dtype << " cells=" << counts.cells
          << " admitted=" << counts.admitted << " supplied=" << counts.supplied << " native=" << counts.native()
          << " deferred=" << counts.deferred << " unverified=" << counts.unverified << "\n";
    out << "COVERAGE_DECODE_CRITICAL_LANE_TOTAL " << lane.lane << " members=" << coverage.members.size()
        << " implemented=" << lane.rows.implemented << " nativeRegion=" << lane.rows.nativeRegion
        << " deviceUnverified=" << lane.rows.deviceUnverified << " nativeDeferred=" << lane.rows.nativeDeferred
        << " native=" << lane.rows.native << " unswept=" << lane.unswept << " noRow=" << coverage.noRow
        << " alias=" << coverage.alias << "\n";
  }
  out << "COVERAGE_DECODE_CRITICAL_END members=" << coverage.members.size() << " rows=" << coverage.withRow
      << " noRow=" << coverage.noRow << " alias=" << coverage.alias << "\n";
}

// The export's "decodeCritical" object: the members with their evidence and the same per-lane, per-dtype counts as the
// text summary.
std::string decodeCriticalCoverageJson(const DecodeCriticalCoverage& coverage) {
  std::ostringstream json;
  json << "{\"set\":" << coverageJson(kDecodeCriticalSelection) << ",\"members\":" << coverage.members.size()
       << ",\"rows\":" << coverage.withRow << ",\"noRow\":" << coverage.noRow << ",\"alias\":" << coverage.alias
       << ",\"problems\":" << coverage.problems << ",\"ops\":[";
  for (size_t i = 0; i < coverage.members.size(); ++i) {
    const DecodeCriticalMember& member = coverage.members[i];
    if (i > 0) json << ',';
    json << "{\"op\":" << coverageJson(member.op->row)
         << ",\"status\":" << coverageJson(decodeCriticalRowStatusName(member.status))
         << ",\"evidence\":" << coverageJson(decodeCriticalEvidenceName(member.op->evidence))
         << ",\"paths\":" << coverageJson(decodeCriticalPathNames(member.op->paths))
         << ",\"because\":" << coverageJson(member.op->because) << '}';
  }
  json << "],\"lanes\":[";
  for (size_t i = 0; i < coverage.lanes.size(); ++i) {
    const DecodeCriticalLaneCounts& lane = coverage.lanes[i];
    if (i > 0) json << ',';
    json << "{\"lane\":" << coverageJson(lane.lane) << ",\"implemented\":" << lane.rows.implemented
         << ",\"nativeRegion\":" << lane.rows.nativeRegion << ",\"deviceUnverified\":" << lane.rows.deviceUnverified
         << ",\"nativeDeferred\":" << lane.rows.nativeDeferred << ",\"native\":" << lane.rows.native
         << ",\"unswept\":" << lane.unswept << ",\"dtypes\":[";
    for (size_t j = 0; j < lane.dtypes.size(); ++j) {
      const DecodeCriticalDtypeCounts& counts = lane.dtypes[j];
      if (j > 0) json << ',';
      json << "{\"dtype\":" << coverageJson(counts.dtype) << ",\"cells\":" << counts.cells
           << ",\"admitted\":" << counts.admitted << ",\"supplied\":" << counts.supplied
           << ",\"native\":" << counts.native() << ",\"deferred\":" << counts.deferred
           << ",\"unverified\":" << counts.unverified << '}';
    }
    json << "]}";
  }
  json << "]}";
  return json.str();
}

// Row-level coverage of the checkable-only lanes (RowDispatch.h section 6b:
// the SDK-free projections of the ACL and NNAPI tables, compiled on every
// host). No planner-visible registry holds them, so the cell sweep never
// reaches them and a host without the vendor SDK could not say which rows
// those lanes take. Their tables answer admitDispatch like any other lane's,
// so the same cell walk decides each row:
//   COVERAGE_CHECKABLE_LANE <engine> <kind> profiles=<n>
//   COVERAGE_CHECKABLE_CELL <engine> <row> <dtype> <verdict> [<cause> [<detail>]]
//       one per swept dtype cell, spelled as a registered lane's COVERAGE line
//       (appendCoverageCellRecord), so a checkable lane's verdicts carry their
//       causes and decline reasons as a registered lane's do
//   COVERAGE_ROW / COVERAGE_ROW_TOTAL   as for a registered lane
//   COVERAGE_CHECKABLE_LANE_ERROR <engine> <what>
//       the lane's walk threw; none of its cell or row lines is written
// No "COVERAGE <engine> ..." cell and no COVERAGE_LANES, COVERAGE_LANE_KIND
// or COVERAGE_LANE_ROUTES entry names these lanes: those lines name lanes this
// artifact can select, and their readers execute what they list. A
// COVERAGE_CHECKABLE_CELL line does not start with "COVERAGE ", so no cell-line
// reader takes it for one. A projection carries the lane's token tables and the
// ProgramApiMapping list the real lane registers (aclPrimitiveMappings,
// nnapiApiMappings), so admission resolves a vendor-mapped region against the
// same mappings here as on the real lane.
// An engine that is also registered (a host that has the SDK) is skipped: the
// sweep above already reports it from the real tables.
// One lane that cannot be walked does not hide the registered lanes' report.
// ADR-0202 Decision 4: per-lane and per-phase steady_clock marks logged through
// DSP_DIAG(COMPILE) and verbose stderr (never appended to report text, preserving
// byte-for-byte determinism across repeat calls).
void emitCoverageTimingMark(const char* report, const std::string& section,
                            std::chrono::steady_clock::time_point start) {
  const long long ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  DSP_DIAG(COMPILE, "REPORT_SECTION_MS %s %s %lld", report, section.c_str(), ms);
  if (sd::Environment::getInstance().isVerbose()) {
    std::fprintf(stderr, "REPORT_SECTION_MS %s %s %lld\n", report, section.c_str(), ms);
    std::fflush(stderr);
  }
}

void appendCheckableLaneRowCoverage(std::ostringstream& out, const std::vector<RegisteredLaneTables>& registry,
                                    std::map<std::pair<std::string, DataType>, SlotDescriptor>& samples,
                                    ExtentSetSamples& extentSets) {
  sd::graph::ensureAclLaneMetadata();
  sd::graph::ensureNnapiLaneMetadata();
  std::set<std::string> registered;
  for (const RegisteredLaneTables& entry : registry) registered.insert(entry.engine);
  for (const RegisteredLaneTables& lane : checkableLaneTables()) {
    if (registered.count(lane.engine) != 0) continue;
    const auto laneStart = std::chrono::steady_clock::now();
    std::ostringstream laneOut;
    try {
      ErrorContextProbeGuard errorContextGuard;
      const std::vector<DeviceProfile> profiles = coverageDeviceProfiles(lane.engine);
      laneOut << "COVERAGE_CHECKABLE_LANE " << lane.engine << " " << laneKindName(lane.traits(lane.accessor).kind)
              << " profiles=" << profiles.size() << "\n";
      // The cell set these cells are filed in is keyed on the registered lanes'
      // profiles (coverageSweepFingerprint), not on this lane's. Each cell
      // therefore carries this lane's profile set in its cell name: a device
      // profile registered for this engine later files new cells instead of
      // being served the ones computed without it.
      std::string profileKeys;
      for (const DeviceProfile& device : profiles) profileKeys += device.profileKey() + "\n";
      const std::string cellSet = std::string(kCheckableProfileSuffix) + dispatchValueHashHex(profileKeys);
      const long long laneRssBefore = DSP_DIAG_ENABLED(MEMORY) ? coverageRssBytes() : -1;
      RowCoverageTotals totals;
      OneValueWholeTally oneValueOwn;
      OneValueWholeTally oneValueExtent;
      for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
        RowCoverageTally tally;
        forEachSweptCell(lane, profiles, spec, samples, extentSets, cellSet, true,
                         [&](int alternative, const CoverageKey& key, const CachedCoverageCell& cell) {
          tallyOneValueWhole(alternative >= 0 ? oneValueExtent : oneValueOwn, cell);
          // An alternative extent set's cell is its own record, never tallied into the row's COVERAGE_ROW.
          if (alternative >= 0) {
            appendExtentSetCellLines(laneOut, lane.engine, key, cell, "COVERAGE_CHECKABLE_EXTENT_CELL", nullptr);
            return;
          }
          tallyRowCoverage(tally, cell.row.verdict, cell.centralProgram.mapping);
          const KernelLaneCoverageCell checkableCell = makeKernelLaneCoverageCell(lane.engine, key, cell.row);
          appendCoverageCellRecord(laneOut, "COVERAGE_CHECKABLE_CELL", checkableCell);
          appendCellMappingLine(laneOut, checkableCell, cell.centralProgram.mapping);
          appendCellReasonLine(laneOut, checkableCell);
        });
        appendRowCoverageLine(laneOut, lane.engine, spec->name, tally, totals);
      }
      appendRowCoverageTotalLine(laneOut, lane.engine, totals);
      appendOneValueWholeLine(laneOut, lane.engine, oneValueOwn, oneValueExtent);
      // The same per-lane line the registered lanes' sweep writes, so this
      // walk's growth is attributed to its lane as theirs is.
      if (laneRssBefore >= 0) {
        const long long laneRssAfter = coverageRssBytes();
        DSP_DIAG(MEMORY, "catalog probe lane: sweep=row lane=%s rssDelta=%lld rssBytes=%lld", lane.engine.c_str(),
                 laneRssAfter >= 0 ? laneRssAfter - laneRssBefore : -1LL, laneRssAfter);
      }
      out << laneOut.str();
      emitCoverageTimingMark("coverage", "checkable=" + lane.engine, laneStart);
    } catch (const std::exception& e) {
      std::string what = e.what();
      std::replace(what.begin(), what.end(), '\n', ' ');
      if (what.empty()) what = "exception without a message";
      out << "COVERAGE_CHECKABLE_LANE_ERROR " << lane.engine << " " << what << "\n";
      emitCoverageTimingMark("coverage", "checkable=" + lane.engine, laneStart);
    }
  }
}
}  // namespace

// See KernelLaneCoverage.h's doc comment. Independent entry point into the same row sweep
// formatKernelLaneCoverageReport's COVERAGE section walks (registerBuiltinKernelSpecs,
// ensureArtifactExportLanesRegistered, registeredLaneTables, cachedEngineLaneCoverage) --
// mirrors crossCheckEmissionDefects' own preamble immediately below, minus the text/RSS-
// diagnostic side work neither that function nor this one need. Safe to call before, after, or
// without ever calling formatKernelLaneCoverageReport: cachedEngineLaneCoverage's cache is keyed
// on (sweep, engine, name, dtypeName) alone, so whichever of this function or
// formatKernelLaneCoverageReport reaches a given cell first is the one that actually runs the
// admission predicate; the other reads the cached result.
std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells() {
  return collectKernelLaneCoverageCells(std::set<std::string>());
}

// See DecodeCriticalOps.h: the summary block of the decode-critical set, from the cells of its member rows.
std::string formatDecodeCriticalSummary() {
  std::ostringstream out;
  appendDecodeCriticalSummary(out, computeDecodeCriticalCoverage());
  return out.str();
}

namespace {

// Op-based delegation (ADR-0155): one COVERAGE_DELEGATION_EAGER line per censused row of `rows`
// (every censused row when null), DERIVED when it receives its translated inputs from the central
// region, HAND_WRITTEN when a hand-written helper still serves it. `counts` (optional) receives the
// derived / hand-written totals per device. Several parity tests match the line with an anchored
// `(DERIVED|HAND_WRITTEN)$` regex, so its text stays byte-for-byte as it is.
void appendDelegationCensusRowLines(std::ostringstream& out, const std::set<std::string>* rows,
                                    std::map<std::string, std::pair<size_t, size_t>>* counts) {
  for (const DelegationCensusEntry& entry : derivedDelegationCensus()) {
    if (rows != nullptr && rows->count(entry.row) == 0) continue;
    out << "COVERAGE_DELEGATION_EAGER " << coverageToken(entry.device) << " " << entry.engine << " " << entry.row
        << " " << delegationCensusStateName(entry.state) << "\n";
    if (counts == nullptr) continue;
    auto& deviceCounts = (*counts)[coverageToken(entry.device)];
    if (entry.state == DelegationCensusState::DERIVED) ++deviceCounts.first;
    else ++deviceCounts.second;
  }
}

// The dtype answers of the same rows, asked at the moment of the call (DerivedDelegationHelper.h), so
// they state the numerics permission the process holds right now:
//   COVERAGE_DELEGATION_EAGER_DTYPE <device> <engine> <row> <dtype>
//     one line per (device, engine, row, dtype) admission the vendor's own mapping table resolves --
//     the eager-delegation counterpart of the COVERAGE row/dtype matrix, for the samediff::Engine
//     PlatformHelper dispatch of ADR-0163, not a compiled graph lane;
//   COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE <device> <engine> <row> <dtype> <reason>
//     its complement: for every dtype a row declares that the sweep did not admit, the cause the real
//     admission gate gave for that dtype's own sample. The reason is last so it may contain spaces,
//     and is folded onto one line.
void appendDelegationCensusDtypeLines(std::ostringstream& out, const std::set<std::string>* rows) {
  for (const DelegationCensusDtypeEntry& entry : derivedDelegationCensusDtypes(rows)) {
    out << "COVERAGE_DELEGATION_EAGER_DTYPE " << coverageToken(entry.device) << " " << entry.engine << " "
        << entry.row << " " << entry.dtype << "\n";
    if (!entry.form.empty()) {
      out << "COVERAGE_DELEGATION_EAGER_FORM " << coverageToken(entry.device) << " " << entry.engine << " "
          << entry.row << " " << entry.dtype << " " << entry.form << "\n";
    }
  }
  for (const DelegationCensusDtypeDeclineEntry& entry : derivedDelegationCensusDtypeDeclines(rows)) {
    std::string reason = entry.reason;
    std::replace(reason.begin(), reason.end(), '\n', ' ');
    std::replace(reason.begin(), reason.end(), '\r', ' ');
    out << "COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE " << coverageToken(entry.device) << " " << entry.engine << " "
        << entry.row << " " << entry.dtype << " " << reason << "\n";
  }
}

// Runtime evidence, re-read on every report (ADR-0159 §3w): every eager call committed through the exact-widening
// adapter, per (op, served boundary), the boundary last so it may contain spaces:
//   COVERAGE_DELEGATION_WIDENED <api> <op> count=<n> <served boundary>
// Rendered wherever the decline evidence is, so a widened cell is stated as such beside the declines.
void appendDelegationWideningLines(std::ostringstream& out, const std::set<std::string>* rows) {
  for (const DelegationWideningEntry& entry : delegationWidenedCalls()) {
    if (rows != nullptr && rows->count(entry.op) == 0) continue;
    std::string served = entry.served;
    std::replace(served.begin(), served.end(), '\n', ' ');
    out << "COVERAGE_DELEGATION_WIDENED " << coverageToken(entry.api) << " " << entry.op << " count=" << entry.count
        << " " << served << "\n";
  }
}

// Runtime evidence, re-read on every report: the latest admission decline of each derived helper
// (DerivedDelegationHelper.h delegationLastDeclines) for an op of `rows` (every op when null), the
// reason last so it may contain spaces. The row sweep renders it too, so the question "why did the
// vendor decline this op just now" is answered without running the whole catalog.
void appendDelegationDeclineLines(std::ostringstream& out, const std::set<std::string>* rows) {
  for (const DelegationDeclineEntry& entry : delegationLastDeclines()) {
    if (rows != nullptr && rows->count(entry.op) == 0) continue;
    out << "COVERAGE_DELEGATION_DECLINE " << coverageToken(entry.device) << " " << entry.engine << " " << entry.op
        << " count=" << entry.count << " " << entry.reason << "\n";
  }
  appendDelegationWideningLines(out, rows);
}

}  // namespace

// The eager-delegation census of every row (KernelLaneCoverage.h): the lines the full coverage report's
// delegation section renders, through the same appenders, with no lane cell swept.
std::string formatDelegationCensusReport() {
  registerBuiltinKernelSpecs();
  std::ostringstream out;
  std::map<std::string, std::pair<size_t, size_t>> delegationCounts;
  appendDelegationCensusRowLines(out, nullptr, &delegationCounts);
  for (const auto& entry : delegationCounts)
    out << "COVERAGE_DELEGATION_EAGER_ROUTES " << entry.first << " derived=" << entry.second.first
        << " hand_written=" << entry.second.second << "\n";
  appendDelegationCensusDtypeLines(out, nullptr);
  for (const DelegationUnservedSampleEntry& entry : delegationUnservedUnresolvedSamples())
    out << "COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED " << entry.row << " " << entry.kind << " "
        << coverageToken(entry.devices) << " " << entry.reason << "\n";
  appendDelegationDeclineLines(out, nullptr);
  return out.str();
}

namespace {
// ADR-0202: the renderers the whole report (formatKernelLaneCoverageReport) and its scoped entries share, so a scoped
// entry's line is the whole report's line by construction, never a second rendering of it.

// A row's COVERAGE_EXPECTED lines, one per census key (coverageKeysOf: a keyed row expects every (dtype, target) pair
// native accepts, each its own cell), then a COVERAGE_BASE_NOT_A_CELL line, with why, per swept base of a cell-is-output
// row that is no cell of it (outputCellBaseRefusal).
void appendRowExpectedLines(std::ostringstream& out, const KernelSpec* row) {
  for (const CoverageKey& key : rowCoverageKeys(row))
    out << "COVERAGE_EXPECTED " << row->name << " " << key.token << "\n";
  const int typeArgument = memoizedOutputTypeArgument(row);
  if (typeArgument < 0 || nativeCoverageKeyedRow(row)) return;
  const uint32_t swept = effectiveKernelSpecDtypes(row);
  for (const auto& bit : kernelDTypeBitNames()) {
    const DataType base = kernelDTypeBitToDataType(bit.first);
    if ((swept & bit.first) == 0 || base == DataType::UNKNOWN) continue;
    int64_t value = 0;
    const std::string refusal = outputCellBaseRefusal(*row, typeArgument, base, value);
    if (!refusal.empty()) out << "COVERAGE_BASE_NOT_A_CELL " << row->name << " " << bit.second << " " << refusal << "\n";
  }
}

// What a native identity's COVERAGE_NATIVE line and its export entry state. A single loaded artifact cannot attest to a
// different artifact's native availability: this build's own is REGISTERED, the other UNASSESSED, so UNKNOWN stays
// distinct from absent and CPU and CUDA census exports join without inventing cross-backend coverage. `mask` is the
// identity's native dtype cells, `rowName` its KernelSpec row ("-" for none).
struct NativeIdentityFacts {
  std::string cpu = "UNASSESSED";
  std::string cuda = "UNASSESSED";
  std::string mask;
  std::string rowName;
};

NativeIdentityFacts nativeIdentityFacts(const NativeCoverageIdentity& identity) {
  NativeIdentityFacts facts;
#ifdef SD_CUDA
  facts.cuda = "REGISTERED";
#elif defined(SD_BACKEND_TYPE_CPU)
  facts.cpu = "REGISTERED";
#endif
  for (const auto& dtype : identity.dtypes) {
    if (!facts.mask.empty()) facts.mask += ',';
    facts.mask += dtype.second;
  }
  facts.rowName = identity.row == nullptr ? "-" : identity.row->name;
  return facts;
}

std::string coverageNativeLine(const NativeCoverageIdentity& identity, const NativeIdentityFacts& facts) {
  std::ostringstream line;
  line << "COVERAGE_NATIVE " << identity.key << " " << nativeCoverageKindName(identity) << " "
       << identity.primary << " " << facts.cpu << " " << facts.cuda << " " << (facts.mask.empty() ? "-" : facts.mask)
       << " " << facts.rowName << "\n";
  return line.str();
}

// The native denominator line, "COVERAGE_DENOMINATOR <primary> <legacy> <total>": nativeCoverageIdentities()' own
// counts, so it is the same line wherever that enumeration is rendered (the coverage section, the inventory).
std::string coverageDenominatorLine(size_t primaryCount, size_t legacyCount, size_t identityCount) {
  std::ostringstream line;
  line << "COVERAGE_DENOMINATOR " << primaryCount << " " << legacyCount << " " << identityCount << "\n";
  return line.str();
}

// `types`' dtype names, comma-joined.
std::string coverageTypeListText(const std::vector<DataType>& types) {
  std::string result;
  for (DataType type : types) {
    if (!result.empty()) result += ',';
    result += nativeCoverageDtypeName(type);
  }
  return result;
}

// The census cell key of one evidence record (nativeCoverageCellKey: its row, its dtype cell, the type it wrote output 0
// at): the key the identity cells carry, so a COVERAGE_OBSERVED line and the export name the cell the evidence is for.
std::string centralEvidenceCellKey(const CentralLaneEvidence& evidence) {
  return nativeCoverageCellKey(KernelSpecRegistry::getInstance().find(evidence.row), evidence.dtype,
                               evidence.outputs.empty() ? DataType::UNKNOWN : evidence.outputs[0]);
}

bool evidenceHasStage(const CentralLaneEvidence& evidence, CentralLaneEvidenceStage stage) {
  return (evidence.stages & static_cast<uint8_t>(stage)) != 0;
}

std::string coverageObservedLine(const CentralLaneEvidence& evidence, const std::string& evidenceKey) {
  std::ostringstream line;
  line << "COVERAGE_OBSERVED " << evidence.engine << " " << evidence.identity << " " << evidenceKey << " "
       << evidence.row << " " << evidenceHasStage(evidence, CentralLaneEvidenceStage::GENERATED) << " "
       << evidenceHasStage(evidence, CentralLaneEvidenceStage::COMPILED) << " "
       << evidenceHasStage(evidence, CentralLaneEvidenceStage::EXECUTED) << " "
       << evidenceHasStage(evidence, CentralLaneEvidenceStage::CACHE_REUSED) << " "
       << coverageToken(coverageTypeListText(evidence.inputs)) << " "
       << coverageToken(coverageTypeListText(evidence.outputs)) << " " << nativeCoverageDtypeName(evidence.compute)
       << " " << coverageToken(evidence.artifact) << "\n";
  return line.str();
}

// The evidence stages recorded for each (engine, identity, cell key) (centralEvidenceCellKey), the stages the identity
// cells' COVERAGE_NATIVE_LANE / COVERAGE_NATIVE_OBSERVED lines read.
using ObservedCells = std::map<std::tuple<std::string, std::string, std::string>, uint8_t>;

ObservedCells observedCellStages(const std::vector<CentralLaneEvidence>& observations) {
  ObservedCells cells;
  for (const auto& evidence : observations)
    cells[{evidence.engine, evidence.identity, centralEvidenceCellKey(evidence)}] |= evidence.stages;
  return cells;
}

// One lane's identity cell as its COVERAGE_NATIVE_LANE line, its COVERAGE_NATIVE_OBSERVED line and the export state it.
// Admission is the lane's own typed translation of the cell's complete central program: CENTRAL_TYPED_ADMISSION alone,
// on a production walk its typed probe verified. A SUPPLY cell is the lane running the slot's own native op as a native
// region, never admission on any lane: it keeps its verdict and route and is counted as supplied. The evidence flags are
// the cell's recorded stages (observedCellStages).
struct NativeLaneCellState {
  bool production = false;
  bool typedProbeVerified = false;
  bool admitted = false;
  bool built = false;
  bool executed = false;
  bool emitted = false;
  bool cached = false;
};

NativeLaneCellState nativeLaneCellState(const CachedCoverageCell& coverageCell, uint8_t observed) {
  NativeLaneCellState state;
  state.production = coverageCell.production;
  state.typedProbeVerified = coverageCell.row.typedProbeVerified;
  state.admitted = state.production && state.typedProbeVerified &&
                   coverageCell.row.verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION;
  state.built = (observed & static_cast<uint8_t>(CentralLaneEvidenceStage::COMPILED)) != 0;
  state.executed = (observed & static_cast<uint8_t>(CentralLaneEvidenceStage::EXECUTED)) != 0;
  state.emitted =
      state.built || state.executed || (observed & static_cast<uint8_t>(CentralLaneEvidenceStage::GENERATED)) != 0;
  state.cached = (observed & static_cast<uint8_t>(CentralLaneEvidenceStage::CACHE_REUSED)) != 0;
  return state;
}

// The cause an identity cell's COVERAGE_NATIVE_LANE line states. SCALAR_INT/PAIRWISE_INT/BROADCAST_INT opNums are never
// addressed by number: no Java Op.Type, LegacyOpMapper resolver, NativeOps entry or DynamicShapeSlot wire code reaches
// them. Their kernels run only through the bitwise declarables, each of which names one kernel through
// BroadcastIntOpsTuple::custom (ops/declarable/generic/bitwise/*.cpp). Such a kernel's cell names that declarable
// (LEGACY_ALIAS:<declarable>), so a report credits the cell from the declarable's evidence instead of counting the kernel
// as unreachable -- only when native has no more specific cause.
std::string nativeLaneEffectiveCause(const NativeCoverageIdentity& identity, const std::string& cause) {
  if (!identity.legacy || !cause.empty() ||
      (identity.family != "SCALAR_INT" && identity.family != "PAIRWISE_INT" && identity.family != "BROADCAST_INT"))
    return cause;
  const char* declarable = legacyIntKernelDeclarable(identity.primary);
  if (declarable == nullptr)
    throw std::runtime_error("legacy " + identity.family + " kernel " + identity.primary +
                             " has no bitwise declarable that runs it");
  return "LEGACY_ALIAS:" + nativeCoverageDeclarableKey(declarable);
}

std::string coverageNativeLaneLine(const std::string& engine, const NativeCoverageIdentity& identity,
                                   const CoverageKey& key, const NativeLaneCellState& state, const LaneCoverageRow& cell,
                                   const std::string& effectiveCause) {
  std::ostringstream line;
  line << "COVERAGE_NATIVE_LANE " << engine << " " << identity.key << " " << key.token << " "
       << (identity.row != nullptr ? 1 : 0) << " " << (state.admitted ? 1 : 0) << " " << (state.executed ? 1 : 0) << " "
       << (state.production ? 1 : 0) << " " << laneCoverageVerdictName(cell.verdict) << " "
       << (effectiveCause.empty() ? "-" : effectiveCause) << " " << cell.reason << "\n";
  return line.str();
}

// One lane's identity-cell outcomes as its COVERAGE_LANE_TOTALS and COVERAGE_RUNTIME_AGREEMENT lines state them: the
// SUPPLY and DECLINE cells over the native denominator's identity x dtype cells, counted as their own outcomes (never
// folded into the admission count or into each other), and (ADR-0200 WU-0.3) the cells the census asked the runtime
// member admission about, those whose verdict class differs from its answer, those whose answer production would have
// thrown, and one line per bad cell.
struct LaneIdentityTally {
  std::set<std::pair<std::string, std::string>> suppliedCells;
  std::set<std::pair<std::string, std::string>> declinedCells;
  size_t runtimeAsked = 0;
  size_t runtimeDisagreeing = 0;
  size_t runtimeThrowing = 0;
  std::vector<std::string> runtimeDisagreementLines;
};

void tallyLaneIdentityCell(LaneIdentityTally& tally, const std::string& engine, const NativeCoverageIdentity& identity,
                           const CoverageKey& key, const LaneCoverageRow& cell) {
  const LaneCoverageVerdict verdict = cell.verdict;
  if (verdict == LaneCoverageVerdict::SUPPLY) tally.suppliedCells.insert({identity.key, key.token});
  if (verdict == LaneCoverageVerdict::DECLINE) tally.declinedCells.insert({identity.key, key.token});
  if (cell.runtimeClass == RuntimeAdmissionClass::NOT_ASKED) return;
  ++tally.runtimeAsked;
  const bool agrees = runtimeAdmissionClassOfVerdict(verdict) == cell.runtimeClass;
  if (!agrees) ++tally.runtimeDisagreeing;
  if (cell.runtimeThrew) ++tally.runtimeThrowing;
  if (!agrees || cell.runtimeThrew)
    tally.runtimeDisagreementLines.push_back("COVERAGE_RUNTIME_DISAGREEMENT " + engine + " " + identity.key + " " +
                                             key.token + " census=" + laneCoverageVerdictName(verdict) + " runtime=" +
                                             runtimeAdmissionClassName(cell.runtimeClass) +
                                             (cell.runtimeThrew ? " THREW" : ""));
}

// The actual emission witness: engine -> the rows its central emission path itself generated, compiled or executed in
// this process (recordCentralEmissionWitness only retains registered engines). Admission is not emission.
std::map<std::string, std::set<std::string>> laneEmissionWitnesses(const std::vector<CentralLaneEvidence>& observations) {
  std::map<std::string, std::set<std::string>> witnesses;
  for (const auto& evidence : observations)
    if (observedEmission(evidence)) witnesses[evidence.engine].insert(evidence.row);
  return witnesses;
}

// `engine`'s witnessed rows intersected with the report's central rows: never the admission count, never a native
// supply.
size_t laneEmissionWitnessCount(const std::map<std::string, std::set<std::string>>& witnesses,
                                const std::string& engine, const std::vector<const KernelSpec*>& centralRows) {
  size_t witnessed = 0;
  const auto found = witnesses.find(engine);
  if (found == witnesses.end()) return 0;
  for (const KernelSpec* row : centralRows)
    if (found->second.count(row->name) > 0) ++witnessed;
  return witnessed;
}

// Per-backend honesty totals (task #656): the complete native denominator, the report's central rows, actual emission
// (the witness), and native SUPPLY / DECLINE as separate counted outcomes. Read by tools/agent-workflow/
// coverage_tables.py's COVERAGE_LANE_TOTALS parser; never a restatement of admission as emission, and the supplied
// column is never part of an admission count. Then ADR-0200 WU-0.3's census vs the runtime member admission on the same
// dispatch, read by KernelLaneCoverageRuntimeInvariantTest (asked, disagreeing, threw; the target is 0 disagreeing and
// 0 threw), and the bad cells.
void appendLaneTotalsLines(std::ostringstream& out, const std::string& engine, size_t identityCount,
                           size_t centralRowCount, size_t witnessed, const LaneIdentityTally& tally) {
  out << "COVERAGE_LANE_TOTALS " << engine << " " << identityCount << " " << centralRowCount << " " << witnessed << " "
      << tally.suppliedCells.size() << " " << tally.declinedCells.size() << "\n";
  out << "COVERAGE_RUNTIME_AGREEMENT " << engine << " " << tally.runtimeAsked << " " << tally.runtimeDisagreeing << " "
      << tally.runtimeThrowing << "\n";
  for (const std::string& line : tally.runtimeDisagreementLines) out << line << "\n";
}
}  // namespace

// The "COVERAGE ..." lines of the named rows (KernelLaneCoverage.h), then the eager-delegation
// census of the same rows.
std::string formatKernelLaneCoverageRows(const std::set<std::string>& requested) {
  if (requested.empty()) THROW_EXCEPTION("formatKernelLaneCoverageRows: no row is named");
  // A set token (DecodeCriticalOps.h) stands for the member rows that exist; the summary block follows only a selection
  // that named the whole set.
  const bool wholeSet = rowSelectionHasSetToken(requested);
  const std::set<std::string> rows = expandRowSelection(requested);
  std::ostringstream out;
  // The cells arrive grouped by (engine, row); each group closes with its
  // COVERAGE_ROW line. No COVERAGE_ROW_TOTAL here: a selection is not a lane total.
  CellCallForms callForms;
  CellMappings mappings;
  CellProfiles profileLines;
  std::vector<KernelLaneCoverageCell> extentCells;
  const std::vector<KernelLaneCoverageCell> cells =
      collectCoverageCells(rows, &callForms, &mappings, &extentCells, &profileLines);
  // ADR-0202: the selected rows' COVERAGE_EXPECTED / COVERAGE_BASE_NOT_A_CELL lines, in registry order, by the whole
  // report's renderer (collectCoverageCells registered the builtin rows).
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all())
    if (rows.count(row->name) != 0) appendRowExpectedLines(out, row);
  RowCoverageTally tally;
  RowCoverageTotals selectionTotals;
  for (size_t i = 0; i < cells.size(); ++i) {
    const KernelLaneCoverageCell& cell = cells[i];
    const std::string cellKey = callFormKey(cell.engine, cell.row, cell.dtypeShortName);
    // ADR-0202: the cell's COVERAGE_PROFILE lines, its COVERAGE line and its COVERAGE_CELL_MAPPING line, in the whole
    // report's order and from the same cached cell.
    const auto profile = profileLines.find(cellKey);
    if (profile != profileLines.end()) out << profile->second;
    appendKernelLaneCoverageCellLine(out, cell);
    const auto mapping = mappings.find(cellKey);
    const CellMapping cellMapping = mapping == mappings.end() ? CellMapping::UNKNOWN : mapping->second;
    appendCellMappingLine(out, cell, cellMapping);
    appendCellReasonLine(out, cell);
    const auto form = callForms.find(cellKey);
    if (form != callForms.end()) out << callFormLine(cell.engine, cell.row, cell.dtypeShortName, form->second);
    tallyRowCoverage(tally, cell.verdict, cellMapping);
    const bool groupEnds =
        i + 1 == cells.size() || cells[i + 1].engine != cell.engine || cells[i + 1].row != cell.row;
    if (groupEnds) {
      appendRowCoverageLine(out, cell.engine, cell.row, tally, selectionTotals);
      tally = RowCoverageTally();
    }
  }
  // ADR-0194: each selected row's alternative extent sets' cells, after the rows' own, as COVERAGE_EXTENT_CELL records
  // with the call form a non-default form decided (COVERAGE_EXTENT_CALL_FORM): never a COVERAGE_ROW's cells.
  for (const KernelLaneCoverageCell& cell : extentCells) {
    appendCoverageCellRecord(out, "COVERAGE_EXTENT_CELL", cell);
    const auto form = callForms.find(callFormKey(cell.engine, cell.row, cell.dtypeShortName));
    if (form != callForms.end())
      out << callFormLine(cell.engine, cell.row, cell.dtypeShortName, form->second, "COVERAGE_EXTENT_CALL_FORM");
  }
  // ADR-0202: the COVERAGE_NATIVE line of every native identity whose KernelSpec row is selected, then its
  // COVERAGE_NATIVE_LANE line on every registered lane and census key: the whole report's identity sweep over the
  // selection's identities alone, through the same cells ("identity" cachedEngineLaneCoverage, which a declarable
  // identity shares with its row's default-form cell), the same fingerprint and the same renderers.
  const auto registry = registeredLaneTables();
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  ObservedCells observedCells = observedCellStages(centralLaneEvidence());
  size_t primaryCount = 0;
  size_t legacyCount = 0;
  for (const NativeCoverageIdentity& identity : nativeCoverageIdentities(primaryCount, legacyCount)) {
    if (identity.row == nullptr || rows.count(identity.row->name) == 0) continue;
    out << coverageNativeLine(identity, nativeIdentityFacts(identity));
    const std::vector<CoverageKey> keys = identityCoverageKeys(identity);
    for (const auto& entry : registry) {
      for (const CoverageKey& key : keys) {
        const CachedCoverageCell coverageCell = cachedEngineLaneCoverage(
            "identity", identity.key, entry, profiles[entry.engine], identity.row, key, samples, &identity);
        const NativeLaneCellState state =
            nativeLaneCellState(coverageCell, observedCells[{entry.engine, identity.key, key.token}]);
        out << coverageNativeLaneLine(entry.engine, identity, key, state, coverageCell.row,
                                      nativeLaneEffectiveCause(identity, coverageCell.row.cause));
      }
    }
  }
  // No COVERAGE_DELEGATION_EAGER_ROUTES here either: a selection is not a vendor total.
  appendDelegationCensusRowLines(out, &rows, nullptr);
  appendDelegationCensusDtypeLines(out, &rows);
  appendDelegationDeclineLines(out, &rows);
  // The decode-critical set: a marker per member row of the selection, then the whole set's summary.
  appendDecodeCriticalMarkerLines(out, rows);
  if (wholeSet) appendDecodeCriticalSummary(out, computeDecodeCriticalCoverage());
  return out.str();
}

namespace {
// ADR-0202: a lane selection names registered lanes only. A name that is not one is refused before any lane is asked:
// the lane loops match names exactly, so a misspelling, or a lane this build does not register, would otherwise select
// nothing and read as "that lane has no cells".
void requireRegisteredLanes(const std::set<std::string>& engines, const std::vector<RegisteredLaneTables>& registry) {
  for (const std::string& engine : engines) {
    bool registered = false;
    for (const RegisteredLaneTables& entry : registry) registered = registered || entry.engine == engine;
    if (registered) continue;
    std::string names;
    for (const RegisteredLaneTables& entry : registry) names += (names.empty() ? "" : ",") + entry.engine;
    const std::string message =
        "coverage lane selection: '" + engine + "' is not a registered lane (registered: " + names + ")";
    THROW_EXCEPTION(message.c_str());
  }
}

std::vector<KernelLaneCoverageCell> collectCoverageCells(const std::set<std::string>& requested,
                                                         CellCallForms* callForms, CellMappings* mappings,
                                                         std::vector<KernelLaneCoverageCell>* extentCells,
                                                         CellProfiles* profileLines,
                                                         const std::set<std::string>* engines) {
  std::vector<KernelLaneCoverageCell> cells;
  registerBuiltinKernelSpecs();
  // A set token stands for its member rows: every entry that reaches the cells reads the same expansion.
  const std::set<std::string> rows = expandRowSelection(requested);
  // A name that is not a registered row's own name is refused before any lane
  // is asked: the row loop below matches names exactly, so an alias or a
  // misspelling would otherwise select nothing and read as "no lane covers
  // this row".
  for (const std::string& name : rows) {
    const KernelSpec* spec = KernelSpecRegistry::getInstance().find(name);
    if (spec == nullptr) {
      const std::string message = "coverage row selection: '" + name + "' is not a registered row";
      THROW_EXCEPTION(message.c_str());
    }
    if (name != spec->name) {
      const std::string message = "coverage row selection: '" + name + "' is an alias of row '" +
                                  std::string(spec->name) + "'; name the row";
      THROW_EXCEPTION(message.c_str());
    }
  }
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  if (engines != nullptr) requireRegisteredLanes(*engines, registry);
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  ExtentSetSamples extentSets;
  for (const auto& entry : registry) {
    const auto laneStart = std::chrono::steady_clock::now();
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      // A lane outside the selection is never asked (ADR-0202); the fingerprint above stays the whole registry's.
      if ((!rows.empty() && rows.count(spec->name) == 0) ||
          (engines != nullptr && !engines->empty() && engines->count(entry.engine) == 0))
        continue;
      forEachSweptCell(entry, profiles[entry.engine], spec, samples, extentSets, std::string(), extentCells != nullptr,
                       [&](int alternative, const CoverageKey& key, const CachedCoverageCell& cell) {
        // An alternative extent set's cell is never one of the row's cells: it goes to `extentCells` alone.
        (alternative >= 0 ? *extentCells : cells).push_back(makeKernelLaneCoverageCell(entry.engine, key, cell.row));
        if (mappings != nullptr)
          (*mappings)[callFormKey(entry.engine, cell.row.rowName, cell.row.dtypeName)] = cell.centralProgram.mapping;
        if (profileLines != nullptr && alternative < 0)
          (*profileLines)[callFormKey(entry.engine, cell.row.rowName, cell.row.dtypeName)] = cell.perProfile;
        if (callForms != nullptr && !cell.callForm.empty())
          (*callForms)[callFormKey(entry.engine, cell.row.rowName, cell.row.dtypeName)] =
              CellCallForm{cell.callForm, cell.callFormIArgs, cell.callFormDArgs};
      });
    }
    emitCoverageTimingMark("census", "lane=" + entry.engine, laneStart);
  }
  return cells;
}
}  // namespace

std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells(const std::set<std::string>& rows) {
  return collectCoverageCells(rows, nullptr, nullptr, nullptr);
}

// KernelLaneCoverage.h. The rows' own cells are swept too (the cell cache answers them) and dropped.
std::vector<KernelLaneCoverageCell> collectKernelLaneAlternativeCoverageCells(const std::set<std::string>& rows) {
  std::vector<KernelLaneCoverageCell> alternatives;
  (void)collectCoverageCells(rows, nullptr, nullptr, &alternatives);
  return alternatives;
}

// KernelLaneCoverage.h (ADR-0202 Decision 2).
std::vector<KernelLaneCoverageCell> collectKernelLaneCoverageCells(const std::set<std::string>& engines,
                                                                   const std::set<std::string>& rows) {
  return collectCoverageCells(rows, nullptr, nullptr, nullptr, nullptr, &engines);
}

// CoverageSweepFingerprint.h (ADR-0202 Decision 6). The same preparation, registry, profiles and fingerprint as
// collectCoverageCells, which feeds that fingerprint to syncCoverageCellCache; no cell is asked.
std::string kernelLaneCoverageSweepFingerprint() {
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  std::string text = coverageSweepFingerprint(registry, profiles);
  text += "\ninputs=" + config::DispatchEpoch::getInstance().describe() + "\n";
  return text;
}

// KernelLaneCoverage.h (ADR-0202 Decision 2).
std::vector<KernelLaneCoverageCell> collectKernelLaneAlternativeCoverageCells(const std::set<std::string>& engines,
                                                                              const std::set<std::string>& rows) {
  std::vector<KernelLaneCoverageCell> alternatives;
  (void)collectCoverageCells(rows, nullptr, nullptr, &alternatives, nullptr, &engines);
  return alternatives;
}

// KernelLaneCoverage.h (ADR-0202 Decision 2). formatKernelLaneCoverageReport's preparation and identity sweep, with the
// lane loop filtered: the same identities, keys, cell cache ("identity" cells, which a declarable identity shares with
// its row's default-form cell), tally (tallyLaneIdentityCell) and renderer (appendLaneTotalsLines).
std::string formatKernelLaneRuntimeAgreementReport(const std::set<std::string>& engines) {
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  requireRegisteredLanes(engines, registry);
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  LaunchContext::defaultContext();
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  size_t primaryCount = 0;
  size_t legacyCount = 0;
  const auto identities = nativeCoverageIdentities(primaryCount, legacyCount);
  std::map<std::string, LaneIdentityTally> laneTallies;
  for (const auto& identity : identities) {
    const std::vector<CoverageKey> keys = identityCoverageKeys(identity);
    for (const auto& entry : registry) {
      if (!engines.empty() && engines.count(entry.engine) == 0) continue;
      for (const CoverageKey& key : keys) {
        const CachedCoverageCell coverageCell = cachedEngineLaneCoverage(
            "identity", identity.key, entry, profiles[entry.engine], identity.row, key, samples, &identity);
        tallyLaneIdentityCell(laneTallies[entry.engine], entry.engine, identity, key, coverageCell.row);
      }
    }
  }
  const auto witnesses = laneEmissionWitnesses(centralLaneEvidence());
  const std::vector<const KernelSpec*> centralRows = KernelSpecRegistry::getInstance().all();
  std::ostringstream out;
  for (const auto& entry : registry) {
    if (!engines.empty() && engines.count(entry.engine) == 0) continue;
    appendLaneTotalsLines(out, entry.engine, identities.size(), centralRows.size(),
                          laneEmissionWitnessCount(witnesses, entry.engine, centralRows), laneTallies[entry.engine]);
  }
  return out.str();
}

// KernelLaneCoverage.h (ADR-0202).
std::string formatKernelLaneObservedCoverageReport() {
  // centralEvidenceCellKey reads each evidence row's census keying, decided over the registered builtin rows.
  registerBuiltinKernelSpecs();
  LaunchContext::defaultContext();
  std::ostringstream out;
  for (const CentralLaneEvidence& evidence : centralLaneEvidence())
    out << coverageObservedLine(evidence, centralEvidenceCellKey(evidence));
  return out.str();
}

namespace {
// The slot one call of `row` is, as the planner's slot holds it: `row` with its declared sample replaced by the call,
// described by the builder every census sample uses (describeRowSampleWithOperandType), then given the call's output
// types. selectedRowGraphOfCall and laneCoverageOfCall (KernelLaneCoverage.h) both describe their call here, so the
// graph a call selects and the lane cell of that call are answered about one slot. `base` receives the census dtype
// the sample is described at (UNKNOWN when no base describes the call and native's refusal stands), `nativeAccepts`
// whether native accepts the call; a refused call's sample is returned as described, before the iArg, tArg and
// output checks. `caller` names the entry in a refusal. Throws as KernelLaneCoverage.h states for
// selectedRowGraphOfCall: a call is never judged as another call.
SlotDescriptor describeRowCall(const KernelSpec& row, const RowGraphCall& call, const char* caller, DataType& base,
                               bool& nativeAccepts) {
  base = DataType::UNKNOWN;
  nativeAccepts = false;
  const auto refuse = [&row, caller](const std::string& what) {
    const std::string message = std::string(caller) + "(" + row.name + "): " + what;
    THROW_EXCEPTION(message.c_str());
  };
  // A call with no operand (range with its bounds as tArgs, eye) is described at its output type: a zero-input row's
  // sample is keyed by output 0's type alone (KernelSpec.cpp, the zero-input variant; NativeTypePolicy.h rule 4).
  if (call.inputs.empty() && std::none_of(call.outputTypes.begin(), call.outputTypes.end(),
                                          [](DataType type) { return type != DataType::UNKNOWN; }))
    refuse("the call has no input and types no output");
  KernelSpec sampleRow = row;
  sampleRow.sampleInputShapes.clear();
  sampleRow.sampleInputValues.clear();
  sampleRow.literalIntInputs.clear();
  for (size_t i = 0; i < call.inputs.size(); ++i) {
    const RowGraphCallInput& input = call.inputs[i];
    const std::string position = "input " + std::to_string(i);
    if (input.type == DataType::UNKNOWN) refuse(position + " has no type");
    sampleRow.sampleInputShapes.emplace_back(input.shape.begin(), input.shape.end());
    if (!input.valuesKnown) continue;
    // A rank-0 literal is spelled by its sample shape: a LiteralIntInputSpec with no shape of its own is built at the
    // operand's sample shape, set from the call above (KernelSpec.cpp validation: a rank-0 sample holds one value).
    LongType length = 1;
    for (LongType extent : input.shape) length *= extent;
    if (length != static_cast<LongType>(input.values.size()))
      refuse(position + " holds " + std::to_string(input.values.size()) + " values for " + std::to_string(length) +
             " elements");
    LiteralIntInputSpec literal;
    literal.operandIndex = static_cast<int>(i);
    literal.values.assign(input.values.begin(), input.values.end());
    literal.dtype = input.type;
    if (input.shape.size() != 1) literal.shape.assign(input.shape.begin(), input.shape.end());
    sampleRow.literalIntInputs.push_back(std::move(literal));
  }
  if (row.variadicFold)
    sampleRow.minVariadicInputs = static_cast<int>(call.inputs.size());
  else
    sampleRow.numInputs = static_cast<int>(call.inputs.size());
  std::vector<IArgParamSpec> iArgs;
  for (size_t k = 0; k < call.iArgs.size(); ++k) {
    const auto declared = std::find_if(row.iArgDefaults.begin(), row.iArgDefaults.end(), [k](const IArgParamSpec& spec) {
      return static_cast<size_t>(spec.iArgIndex) == k;
    });
    IArgParamSpec argument;
    if (declared != row.iArgDefaults.end())
      argument = *declared;
    else
      argument.name = "rowGraphCall";
    argument.iArgIndex = static_cast<decltype(argument.iArgIndex)>(k);
    argument.defaultValue = call.iArgs[k];
    iArgs.push_back(argument);
  }
  sampleRow.iArgDefaults = std::move(iArgs);
  sampleRow.sampleTArgs = call.tArgs;
  // ADR-0194 section 6d (R-1): a variadicFold row's resolution names its template by
  // programIdentityName(templateSpec), which rejects an unregistered stack copy. Intern the
  // call-specialized row under a deterministic identity when variadicFold is set.
  const KernelSpec* describedSampleRow = &sampleRow;
  if (row.variadicFold) {
    std::ostringstream key;
    key << programIdentityName(&row) << "|rowCall:";
    for (size_t i = 0; i < call.inputs.size(); ++i) {
      key << (i ? "," : "") << static_cast<int>(call.inputs[i].type) << "[";
      for (size_t d = 0; d < call.inputs[i].shape.size(); ++d) key << (d ? "x" : "") << call.inputs[i].shape[d];
      key << "]";
    }
    if (!call.iArgs.empty()) {
      key << ";i=";
      for (size_t k = 0; k < call.iArgs.size(); ++k) key << (k ? "," : "") << call.iArgs[k];
    }
    if (!call.tArgs.empty()) {
      key << ";t=";
      for (size_t k = 0; k < call.tArgs.size(); ++k) key << (k ? "," : "") << call.tArgs[k];
    }
    describedSampleRow = internProgramSpec(key.str(), sampleRow);
  }

  const DeviceProfile device;
  // The sample's census dtype (its base): input 0's type first, then each other type the call holds, in operand
  // order. The first base whose sample retypes at most one of the call's inputs describes the call. A mixed call --
  // pointwise_conv2d's HALF input with FLOAT weights and FLOAT bias -- is the FLOAT sample with input 0 retyped,
  // never refused for differing from the HALF sample at two inputs. The graph choice stays the dispatcher's over that
  // one described slot. This widens KernelLaneCoverage.h's "a sample at input 0's type" (left as is: no header
  // fan-out); the call is refused only when no base reaches a one-retype sample.
  std::vector<DataType> bases;
  for (const RowGraphCallInput& input : call.inputs)
    if (std::find(bases.begin(), bases.end(), input.type) == bases.end()) bases.push_back(input.type);
  if (call.inputs.empty()) {
    for (DataType output : call.outputTypes)
      if (output != DataType::UNKNOWN && std::find(bases.begin(), bases.end(), output) == bases.end())
        bases.push_back(output);
  }
  SlotDescriptor sample;
  std::vector<int> retyped;
  bool rejectedBase = false;
  bool rejectedAccepts = false;
  SlotDescriptor rejectedSample;
  std::string unmatched;
  for (DataType candidate : bases) {
    bool accepts = false;
    SlotDescriptor described =
        describeRowSampleWithOperandType(*describedSampleRow, candidate, device, OperandTypeOverride{}, accepts);
    if (described.inputs.size() != call.inputs.size()) {
      if (described.rejection.empty())
        refuse("the sample builder wires " + std::to_string(described.inputs.size()) + " inputs for the call's " +
               std::to_string(call.inputs.size()));
      if (!rejectedBase) {
        rejectedBase = true;
        rejectedAccepts = accepts;
        rejectedSample = std::move(described);
      }
      continue;
    }
    std::vector<int> positions;
    for (size_t i = 0; i < call.inputs.size(); ++i)
      if (described.inputs[i].type != call.inputs[i].type) positions.push_back(static_cast<int>(i));
    if (positions.size() > 1) {
      unmatched += " [" + DataTypeUtils::asString(candidate) + ":";
      for (int i : positions) unmatched += " input " + std::to_string(i);
      unmatched += "]";
      continue;
    }
    base = candidate;
    nativeAccepts = accepts;
    sample = std::move(described);
    retyped = std::move(positions);
    break;
  }
  if (base == DataType::UNKNOWN) {
    if (!rejectedBase)
      refuse("the call types its inputs otherwise than a sample at each of its own input types types them; one "
             "sample retypes one input:" + unmatched);
    // Every describable base retypes two inputs or more, and a base the builder rejects: native's refusal stands.
    nativeAccepts = rejectedAccepts;
    sample = std::move(rejectedSample);
  }
  if (base != DataType::UNKNOWN) {
    if (retyped.size() == 1) {
      OperandTypeOverride operandType;
      operandType.operand = retyped[0];
      operandType.type = call.inputs[static_cast<size_t>(retyped[0])].type;
      sample = describeRowSampleWithOperandType(*describedSampleRow, base, device, operandType, nativeAccepts);
      if (sample.inputs.size() != call.inputs.size() ||
          sample.inputs[static_cast<size_t>(retyped[0])].type != operandType.type)
        refuse("the sample builder does not type input " + std::to_string(retyped[0]) + " " +
               DataTypeUtils::asString(operandType.type));
    }
  }
  if (!nativeAccepts) return sample;
  if (sample.iArgs != call.iArgs) refuse("the sample builder issues other iArgs than the call's");
  if (sample.tArgs != call.tArgs) refuse("the sample builder issues other tArgs than the call's");
  if (call.outputTypes.size() > sample.outputs.size())
    refuse("the call types " + std::to_string(call.outputTypes.size()) + " outputs of a slot with " +
           std::to_string(sample.outputs.size()));
  for (size_t k = 0; k < call.outputTypes.size(); ++k)
    if (call.outputTypes[k] != DataType::UNKNOWN) sample.outputs[k].type = call.outputTypes[k];
  return sample;
}

// Why native refuses a call describeRowCall answered nativeAccepts false for.
std::string nativeRefusalOf(const SlotDescriptor& sample) {
  return "native refuses the call" + (sample.rejection.empty()
                                         ? std::string(": its operand or output types fail the op's descriptor")
                                         : ": " + sample.rejection);
}
}  // namespace

// KernelLaneCoverage.h.
std::string selectedRowGraphOfCall(const KernelSpec& row, const RowGraphCall& call, std::string& nativeReason) {
  nativeReason.clear();
  if (row.composite == nullptr) {
    const std::string message = "selectedRowGraphOfCall(" + row.name +
                                "): the row declares no RowGraph, so no graph selection answers a call of it";
    THROW_EXCEPTION(message.c_str());
  }
  DataType base = DataType::UNKNOWN;
  bool nativeAccepts = false;
  SlotDescriptor sample = describeRowCall(row, call, "selectedRowGraphOfCall", base, nativeAccepts);
  if (!nativeAccepts) {
    nativeReason = nativeRefusalOf(sample);
    return std::string();
  }

  const RowGraph* selected = selectedRowGraphFor(row, sample);
  if (selected == nullptr) {
    nativeReason = "every RowGraph of the row declines the call:";
    for (const RowGraph* candidate : rowGraphCandidates(row))
      nativeReason += " [" + rowGraphSelector(*candidate) + ": " + dispatchRowGraph(sample, row, *candidate).nativeReason + "]";
    return std::string();
  }
  return row.compositeAlternatives.empty() ? row.name : row.name + "@" + rowGraphSelector(*selected);
}

// KernelLaneCoverage.h (coordinator ruling 6c2725a5: the census predicate on a call, evaluated lazily). The engine cell
// the census books (engineLaneCoverage: every coverage device profile of the lane, the first of the best rank), with
// the call's own sample where the row's representative one would stand: centralLaneCoverage reads samples[(row,
// base)] and only sets each profile's device on it. Nothing is cached or reported, so the sweep's cell universe and
// cost are unchanged.
LaneCoverageRow laneCoverageOfCall(const std::string& engine, const KernelSpec& row, const RowGraphCall& call,
                                   std::string& nativeReason) {
  nativeReason.clear();
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  RegisteredLaneTables lane;
  if (!findLaneTables(engine, lane)) {
    const std::string message = "laneCoverageOfCall(" + row.name + "): '" + engine + "' is not a registered lane";
    THROW_EXCEPTION(message.c_str());
  }
  LaunchContext::defaultContext();
  DataType base = DataType::UNKNOWN;
  bool nativeAccepts = false;
  SlotDescriptor sample = describeRowCall(row, call, "laneCoverageOfCall", base, nativeAccepts);
  if (!nativeAccepts) {
    nativeReason = nativeRefusalOf(sample);
    LaneCoverageRow refused;
    refused.rowName = row.name;
    refused.dtypeName = base == DataType::UNKNOWN ? std::string("-") : nativeCoverageDtypeName(base);
    refused.verdict = LaneCoverageVerdict::DECLINE;
    refused.cause = "NATIVE_REFUSES_CALL";
    refused.reason = nativeReason;
    refused.checkpoint = CoverageCheckpoint::PROBE;
    return refused;
  }
  if (base == DataType::UNKNOWN) {
    const std::string message = "laneCoverageOfCall(" + row.name + "): no census base describes the call";
    THROW_EXCEPTION(message.c_str());
  }
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  samples.emplace(std::make_pair(row.name, base), std::move(sample));
  bool production = false;
  CentralProgramEvidence centralProgram;
  return engineLaneCoverage(lane, coverageDeviceProfiles(engine), &row, base, nativeCoverageDtypeName(base), samples,
                            production, nullptr, nullptr, centralProgram);
}

// ADR-0141 gate visibility: the row sweep's own (lane, row, dtype)
// cells, cached the same fingerprinted way formatKernelLaneCoverageReport's
// COVERAGE section uses (cachedEngineLaneCoverage) -- a call here before or
// after a coverage report request shares cost rather than re-sweeping --
// filtered to every DECLINE whose cause classifyLaneCoverageCause tagged
// "EMISSION_DEFECT:<row>" (probeRowEmission caught a throw or failed verify
// after admission's own predicates already answered legal). Each becomes
// one KernelSpecCatalogIssue so crossCheckKernelSpecCatalog() folds it into
// the issue count KernelSpecCatalogConsistencyTest gates on: an admission/
// emission disagreement is a lane bug, never an ordinary coverage gap that
// should keep passing the gate. Production behavior is unchanged -- the
// probe still returns its decline at runtime exactly as before, so a model
// routes the op exactly as it does today; only this gate's verdict changes.
std::vector<KernelSpecCatalogIssue> crossCheckEmissionDefects() {
  std::vector<KernelSpecCatalogIssue> issues;
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  ExtentSetSamples extentSets;
  for (const auto& entry : registry) {
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      // Every swept cell, the row's alternative extent sets' included: a set's defect is its row's, filed against the
      // row and naming the set by its census row token ("<row>@alt<i>"). One issue per (cell, profile, call form)
      // whose own verdict is an EMISSION_DEFECT (CachedCoverageCell::profileDefects), never only the cell's best-rank
      // verdict: that merge hides a defect on one profile whenever another profile admits the call.
      forEachSweptCell(entry, profiles[entry.engine], spec, samples, extentSets, std::string(), true,
                       [&](int, const CoverageKey& key, const CachedCoverageCell& cell) {
        for (const ProfileEmissionDefect& defect : cell.profileDefects) {
          KernelSpecCatalogIssue issue;
          issue.specName = spec->name;
          issue.lookupName = spec->name;
          issue.kind = "EMISSION_DEFECT";
          issue.detail = "lane '" + entry.engine + "' device " + defect.device + " row '" + cell.row.rowName +
                         "' dtype " + key.token +
                         (defect.callForm.empty() ? std::string() : " call form " + defect.callForm) + ": " +
                         defect.reason;
          issues.push_back(issue);
        }
      });
    }
  }
  // A LEGACY native identity computes its own cells: cachedEngineLaneCoverage files them apart from the row sweep
  // (sharesRowDefault is false for a legacy identity, whose sample centralLaneCoverage retargets at the alias' own entry
  // point, and whose row may be a legacyPlaced copy). A defect on a legacy alias alone is therefore in no row cell, and
  // is walked here, through the same sweep and cell cache as the coverage report's identity sweep. Every other identity's
  // cell IS its row's default-form cell (sharesRowDefault), already counted above, so it is not walked again.
  size_t primaryCount = 0;
  size_t legacyCount = 0;
  for (const NativeCoverageIdentity& identity : nativeCoverageIdentities(primaryCount, legacyCount)) {
    if (!identity.legacy) continue;
    const std::vector<CoverageKey> keys = identityCoverageKeys(identity);
    const std::string rowName = identity.row != nullptr ? identity.row->name : std::string("-");
    for (const auto& entry : registry) {
      for (const CoverageKey& key : keys) {
        const CachedCoverageCell cell = cachedEngineLaneCoverage("identity", identity.key, entry, profiles[entry.engine],
                                                                 identity.row, key, samples, &identity);
        for (const ProfileEmissionDefect& defect : cell.profileDefects) {
          KernelSpecCatalogIssue issue;
          issue.specName = identity.row != nullptr ? identity.row->name : identity.key;
          issue.lookupName = identity.key;
          issue.kind = "EMISSION_DEFECT";
          issue.detail = "lane '" + entry.engine + "' device " + defect.device + " legacy alias '" + identity.key +
                         "' row '" + rowName + "' dtype " + key.token +
                         (defect.callForm.empty() ? std::string() : " call form " + defect.callForm) + ": " +
                         defect.reason;
          issues.push_back(issue);
        }
      }
    }
  }
  return issues;
}

// See KernelLaneCoverage.h's doc comment. The same walk and cell cache as
// crossCheckEmissionDefects(); only the filter differs.
std::vector<KernelSpecCatalogIssue> crossCheckCentralComputeTypes() {
  std::vector<KernelSpecCatalogIssue> issues;
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  static const std::string kCentralComputeTypeCause = "CENTRAL_COMPUTE_TYPE:";
  ExtentSetSamples extentSets;
  for (const auto& entry : registry) {
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      // The row's alternative extent sets' cells included, filed against the row (crossCheckEmissionDefects).
      forEachSweptCell(entry, profiles[entry.engine], spec, samples, extentSets, std::string(), true,
                       [&](int, const CoverageKey& key, const CachedCoverageCell& cell) {
        const LaneCoverageRow& row = cell.row;
        if (row.cause.compare(0, kCentralComputeTypeCause.size(), kCentralComputeTypeCause) != 0) return;
        KernelSpecCatalogIssue issue;
        issue.specName = spec->name;
        issue.lookupName = spec->name;
        issue.kind = "CENTRAL_COMPUTE_TYPE";
        issue.detail = "lane '" + entry.engine + "' row '" + row.rowName + "' dtype " + key.token + ": " + row.reason;
        issues.push_back(issue);
      });
    }
  }
  return issues;
}

// See KernelLaneCoverage.h's doc comment. Mirrors crossCheckEmissionDefects()'s
// exact walk (same registry, same profiles map, same syncCoverageCellCache
// fingerprint, same cachedEngineLaneCoverage call shape) so the two share
// one cell cache; only the filter predicate differs. `reason`, not `cause`,
// is what every PROBE_MISSING/PROBE_INVALID-producing early return sets to
// one of these two prefixes (the central-dispatch-sample-invalid path
// copies its own "PROBE_INVALID:SAMPLE ..." text into `reason` while
// setting `cause` to "DEVICE_BUILD_UNVERIFIED:<row>" for cachedCell lookup
// purposes), so filtering on `reason` catches every instance uniformly
// regardless of which verdict it also carries.
std::vector<KernelSpecCatalogIssue> crossCheckProbeMissingCells() {
  std::vector<KernelSpecCatalogIssue> issues;
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  static const std::string kProbeMissingPrefix = "PROBE_MISSING:";
  static const std::string kProbeInvalidPrefix = "PROBE_INVALID:";
  ExtentSetSamples extentSets;
  for (const auto& entry : registry) {
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      // The row's alternative extent sets' cells included, filed against the row (crossCheckEmissionDefects).
      forEachSweptCell(entry, profiles[entry.engine], spec, samples, extentSets, std::string(), true,
                       [&](int, const CoverageKey& key, const CachedCoverageCell& cell) {
        const LaneCoverageRow& row = cell.row;
        const bool missing = row.reason.compare(0, kProbeMissingPrefix.size(), kProbeMissingPrefix) == 0;
        const bool invalid = !missing && row.reason.compare(0, kProbeInvalidPrefix.size(), kProbeInvalidPrefix) == 0;
        if (!missing && !invalid) return;
        KernelSpecCatalogIssue issue;
        issue.specName = spec->name;
        issue.lookupName = spec->name;
        issue.kind = missing ? "PROBE_MISSING" : "PROBE_INVALID";
        issue.detail = "lane '" + entry.engine + "' row '" + row.rowName + "' dtype " + key.token + ": " + row.reason;
        issues.push_back(issue);
      });
    }
  }
  return issues;
}

// The lane-table lines of the coverage report: which lanes are registered, the
// devices each is reported against, and what each lane's tables declare. Read
// off the registered tables alone; no admission, sample or emission runs.
static void appendKernelLaneTableLines(std::ostringstream& out, const std::vector<RegisteredLaneTables>& registry,
                                       const std::map<std::string, std::vector<DeviceProfile>>& profiles) {
  out << "COVERAGE_TABLE_LANES ";
  for (size_t i = 0; i < registry.size(); ++i) {
    if (i > 0) out << ',';
    out << registry[i].engine;
  }
  out << "\n";
  for (const auto& entry : registry) {
    out << "COVERAGE_LANE_PROFILES " << entry.engine;
    for (const DeviceProfile& device : profiles.at(entry.engine)) out << " " << coverageToken(device.deviceId);
    out << "\n";
  }
  // Each lane's registered native-region mechanism (LaneTableTraits::
  // nativeRegions), the one fact that turns a native supply into SUPPLY.
  for (const auto& entry : registry) {
    const char* mechanism = entry.traits(entry.accessor).nativeRegions;
    out << "COVERAGE_LANE_NATIVE_REGIONS " << entry.engine << " "
        << (mechanism != nullptr ? coverageToken(mechanism) : std::string("NONE")) << "\n";
  }
  // Each lane's declared kind (LaneTableTraits::kind, LaneKind.h): LOWERING
  // lanes translate central programs to their own IR; DELEGATION lanes may
  // also hand whole regions to vendor primitives. An undeclared or mismatched
  // kind is reported as an audit failure line, never silently defaulted.
  for (const auto& entry : registry) {
    const LaneKind kind = entry.traits(entry.accessor).kind;
    out << "COVERAGE_LANE_KIND " << entry.engine << " " << laneKindName(kind) << "\n";
    const std::string audit = laneKindAuditFailure(entry.engine, kind);
    if (!audit.empty()) out << "COVERAGE_LANE_KIND_AUDIT " << entry.engine << " " << audit << "\n";
  }
  // Each lane's memory domain and whether it claims the kernel status record; a DEVICE lane without it (or an
  // engine with no domain) is an audit failure line, the catalog gate's KERNEL_STATUS_GAP.
  for (const auto& entry : registry) {
    out << "COVERAGE_LANE_MEMORY_DOMAIN " << entry.engine << " "
        << laneMemoryDomainName(engineMemoryDomain(entry.engine))
        << " recordsKernelStatus=" << (entry.recordsKernelStatus ? 1 : 0) << "\n";
    const std::string audit = laneKernelStatusAuditFailure(entry.engine, entry.recordsKernelStatus);
    if (!audit.empty()) out << "COVERAGE_LANE_KERNEL_STATUS_AUDIT " << entry.engine << " " << audit << "\n";
  }
  // Each lane's own TensorLaneTable token translation and, for a token it
  // EMITs, the exact dtypes its covers(op, ...) declaration admits to that
  // EMIT statement (e.g. CONTRACT's tile-product types) -- read straight off
  // the table (RegisteredLaneTables::tensorPrimitive/tensorCoveredTypes,
  // wired generically for every registered lane by buildErasedLaneTableEntry
  // in RowDispatchTemplates.h), never a second hand-maintained per-lane dtype
  // list. One line per (lane, TensorOp), not just CONTRACT, so the report
  // carries no per-token special case either. "ALL" means the table never
  // called covers() for this EMITted token (every type reaches it); "NONE"
  // means the token does not EMIT at all (EXPAND/SUPPLY/REJECT/UNASSIGNED),
  // so no dtype list applies. A covered DataType outside this build's KDT_*
  // short-code mask (kernelDTypeBitNames()) is skipped rather than guessed.
  for (const auto& entry : registry) {
    if (entry.tensorCoveredTypes == nullptr) continue;
    for (int opIndex = 0; opIndex < kTensorOpCount; ++opIndex) {
      const TensorOp op = static_cast<TensorOp>(opIndex);
      const PrimitiveTranslation translation = entry.tensorPrimitive(entry.accessor, op);
      out << "COVERAGE_TENSOR_OP " << entry.engine << " " << tensorOpName(op) << " "
          << primitiveTranslationName(translation);
      if (translation != PrimitiveTranslation::TRANSLATED) {
        out << " NONE\n";
        continue;
      }
      const std::vector<DataType> covered = entry.tensorCoveredTypes(entry.accessor, op);
      if (covered.empty()) {
        out << " ALL";
      } else {
        for (DataType dtype : covered) {
          for (const auto& bit : kernelDTypeBitNames()) {
            if (kernelDTypeBitToDataType(bit.first) != dtype) continue;
            out << " " << bit.second;
            break;
          }
        }
      }
      out << "\n";
    }
  }
}

// The lane-table lines on their own (KernelLaneCoverage.h), with the lanes
// registered the way the coverage report registers them.
std::string formatKernelLaneTableReport() {
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  std::ostringstream out;
  appendKernelLaneTableLines(out, registry, profiles);
  return out.str();
}

// NativeIdentityMaskReport.h. The coverage section's denominator and identity loop (formatKernelLaneCoverageReport)
// without its sweep: the same enumeration, counts, facts and renderers, so each line equals that section's line.
std::string formatNativeIdentityMaskLines() {
  registerBuiltinKernelSpecs();
  size_t primaryCount = 0;
  size_t legacyCount = 0;
  const auto identities = nativeCoverageIdentities(primaryCount, legacyCount);
  std::ostringstream out;
  out << coverageDenominatorLine(primaryCount, legacyCount, identities.size());
  for (const auto& identity : identities) out << coverageNativeLine(identity, nativeIdentityFacts(identity));
  return out.str();
}

std::string formatKernelLaneCoverageReport(const std::string& exportPath) {
  std::ostringstream out;
  std::ostringstream exportedCells;
  bool firstCell = true;
  // The row sweep's cells, one per COVERAGE line: (lane, KernelSpec row, dtype) under the row's default
  // sample or the call form that won the cell. Exported as "rowCells" beside the native identity
  // sweep's "cells".
  std::ostringstream exportedRowCells;
  bool firstRowCell = true;
  if (DSP_DIAG_ENABLED(MEMORY))
    DSP_DIAG(MEMORY, "catalog coverage report begin: rssBytes=%lld", coverageRssBytes());
  // Declare the complete matrix independently of the lane tables. A table
  // that cannot translate a family or dtype must not make the gate pass by
  // reporting a nonempty subset. This is registry metadata, not a claim that any
  // lane admits, emits, or supplies the cell.
  registerBuiltinKernelSpecs();
  // One line per census key (coverageKeysOf): a keyed row expects every (dtype, target) pair native
  // accepts, each its own cell.
  // A swept base of a cell-is-output row that is no cell of it follows its row's expected cells, with why
  // (appendRowExpectedLines, the renderer the row sweep shares).
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) appendRowExpectedLines(out, row);
  // Export-only lanes (Hexagon AOT, Level Zero, Metal, ...) register their
  // compiler-independent KernelLane tables lazily, the first time something
  // calls their registrar -- otherwise only reached from
  // getPlanSegmentsSummaryJson's "exportTargets" walk, never from a coverage
  // census. Running every registrar here first is what makes those lanes
  // visible to registeredLaneTables() below without a census ever having
  // built a real plan segment.
  for (const auto& registration : ensureArtifactExportLanesRegistered())
    out << "COVERAGE_LANE_EXPORT_REGISTRATION " << registration.first << " "
        << (registration.second.empty() ? "OK" : registration.second) << "\n";
  ensureCatalogBackendProfilesRegistered();
  // kEngineStableHlo: same reasoning as the export-lane ensure walk above --
  // this lane's own compile-time admission/emission needs no PJRT device, but
  // nothing else on a coverage/catalog-only run ever constructs a
  // TpuGraphBackend to compile a segment through it, so its file-scope
  // registration is otherwise never observed by this walk.
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::pair<std::string, DataType>, SlotDescriptor> samples;
  ExtentSetSamples extentSets;
  // The devices each engine is reported against come from the central
  // profile tables (coverageDeviceProfiles: canonical sample devices plus
  // every registered device). The catalog backends were constructed above
  // (ensureCatalogBackendProfilesRegistered) only so their live devices are
  // registered; no backend is asked to admit or compile anything here.
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  // The row samples run each row's native shape function on host arrays.
  LaunchContext::defaultContext();
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  appendKernelLaneTableLines(out, registry, profiles);
  syncCoverageCellCache(coverageSweepFingerprint(registry, profiles));
  out << "COVERAGE_EVIDENCE CENTRAL_TYPED_ADMISSION NOT_BUILT NOT_EXECUTED\n";
  // Per engine: {translated, mapped_translate, delegated, native supply, declined} cells.
  std::map<std::string, std::vector<size_t>> routeCounts;
  const bool memoryDiag = DSP_DIAG_ENABLED(MEMORY);
  for (const auto& entry : registry) {
    const auto laneStart = std::chrono::steady_clock::now();
    // Per-lane and per-(lane, row family) RSS deltas under DSP_DIAG(MEMORY):
    // growth spread over many sub-threshold cells still lands on a lane and a
    // family instead of only on the process total.
    const long long laneRssBefore = memoryDiag ? coverageRssBytes() : -1;
    std::map<std::string, std::pair<size_t, long long>> familyRss;  // family -> (cells, summed rss delta)
    RowCoverageTotals rowTotals;
    OneValueWholeTally oneValueOwn;
    OneValueWholeTally oneValueExtent;
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      RowCoverageTally rowTally;
      // The row's swept cells' RSS growth, its alternative extent sets' cells included, attributed to its family.
      const long long rowRssBefore = laneRssBefore >= 0 ? coverageRssBytes() : -1;
      size_t rowCells = 0;
      forEachSweptCell(entry, profiles[entry.engine], spec, samples, extentSets, std::string(), true,
                       [&](int alternative, const CoverageKey& key, const CachedCoverageCell& cell) {
        ++rowCells;
        tallyOneValueWhole(alternative >= 0 ? oneValueExtent : oneValueOwn, cell);
        // An alternative extent set's cell is its own record (COVERAGE_EXTENT_CELL, with its call form), never a dtype
        // cell of the row: COVERAGE_ROW tallies the row's own sample, so its dtypes= stays a dtype count and the lane's
        // row count a row count. The ledger folds the set into the row's state.
        if (alternative >= 0) {
          appendExtentSetCellLines(out, entry.engine, key, cell, "COVERAGE_EXTENT_CELL", "COVERAGE_EXTENT_CALL_FORM");
          return;
        }
        const LaneCoverageRow& row = cell.row;
        const bool production = cell.production;
        out << cell.perProfile;
        out << "COVERAGE_PRODUCTION " << entry.engine << " " << row.rowName << " " << row.dtypeName
            << " " << (production ? 1 : 0) << " " << row.reason << "\n";
        auto& counts = routeCounts[entry.engine];
        if (counts.empty()) counts.assign(5, 0);
        switch (row.route) {
          case LaneRouteClass::TRANSLATED: ++counts[0]; break;
          case LaneRouteClass::MAPPED_TRANSLATE: ++counts[1]; break;
          case LaneRouteClass::DELEGATED: ++counts[2]; break;
          case LaneRouteClass::NATIVE_SUPPLY: ++counts[3]; break;
          default: ++counts[4]; break;
        }
        // KernelLaneCoverageCell's own cause/detail gating (makeKernelLaneCoverageCell) applies
        // the exact "every non-admission verdict has one cause token, then its explanation; a
        // typed admission carries neither" contract this line has always rendered.
        const KernelLaneCoverageCell coverageCell = makeKernelLaneCoverageCell(entry.engine, key, row);
        appendKernelLaneCoverageCellLine(out, coverageCell);
        appendCellMappingLine(out, coverageCell, cell.centralProgram.mapping);
        appendCellReasonLine(out, coverageCell);
        if (!cell.callForm.empty())
          out << callFormLine(entry.engine, row.rowName, row.dtypeName,
                              CellCallForm{cell.callForm, cell.callFormIArgs, cell.callFormDArgs});
        if (!exportPath.empty()) {
          // The same verdict and cause tokens as the COVERAGE line above (makeKernelLaneCoverageCell's
          // gating), the full reason, the call form as COVERAGE_CALL_FORM spells its iArgs, and the
          // operand types of the sample that decided the cell.
          std::string callFormIArgs;
          for (const IArgParamSpec& argument : cell.callFormIArgs) {
            if (!callFormIArgs.empty()) callFormIArgs += ' ';
            callFormIArgs += std::to_string(argument.iArgIndex) + "=" + std::to_string(argument.defaultValue);
          }
          if (!firstRowCell) exportedRowCells << ',';
          firstRowCell = false;
          // `dtype` is the cell's key token ("F32", or "F32>I64" for a keyed row); `baseDtype` and
          // `targetDtype` are its typed parts, `targetDtype` "-" for a row that is not keyed.
          exportedRowCells << "{\"lane\":" << coverageJson(entry.engine) << ",\"row\":" << coverageJson(row.rowName)
              << ",\"dtype\":" << coverageJson(row.dtypeName)
              << ",\"baseDtype\":" << coverageJson(key.base == DataType::UNKNOWN ? key.token : nativeCoverageDtypeName(key.base))
              << ",\"targetDtype\":" << coverageJson(key.target == DataType::UNKNOWN ? std::string("-") : nativeCoverageDtypeName(key.target))
              << ",\"verdict\":" << coverageJson(laneCoverageVerdictName(coverageCell.verdict))
              << ",\"route\":" << coverageJson(laneRouteClassName(row.route))
              << ",\"cause\":" << coverageJson(coverageCell.cause) << ",\"reason\":" << coverageJson(row.reason)
              << ",\"checkpoint\":" << coverageJson(coverageCheckpointName(row.checkpoint))
              << ",\"routeCause\":"
              << coverageJson(row.routeCause == RouteCause::NONE ? "-" : routeCauseName(row.routeCause))
              << ",\"declinedFamily\":" << coverageJson(row.declinedFamily.empty() ? std::string("-") : row.declinedFamily)
              << ",\"productionAdmitted\":" << (production ? "true" : "false")
              << ",\"callForm\":" << coverageJson(cell.callForm)
              << ",\"callFormIArgs\":" << coverageJson(callFormIArgs)
              << ",\"probed\":" << (cell.probe.probed ? "true" : "false")
              << ",\"probeInputTypes\":" << coverageJson(coverageProbeTypesText(cell.probe.inputs))
              << ",\"probeOutputTypes\":" << coverageJson(coverageProbeTypesText(cell.probe.outputs)) << '}';
        }
        tallyRowCoverage(rowTally, coverageCell.verdict, cell.centralProgram.mapping);
      });
      if (rowRssBefore >= 0) {
        const long long rowRssAfter = coverageRssBytes();
        auto& family = familyRss[kernelCategoryName(spec->category)];
        family.first += rowCells;
        if (rowRssAfter >= 0) family.second += rowRssAfter - rowRssBefore;
      }
      appendRowCoverageLine(out, entry.engine, spec->name, rowTally, rowTotals);
    }
    appendRowCoverageTotalLine(out, entry.engine, rowTotals);
    appendOneValueWholeLine(out, entry.engine, oneValueOwn, oneValueExtent);
    if (laneRssBefore >= 0) {
      for (const auto& family : familyRss)
        DSP_DIAG(MEMORY, "catalog probe family: sweep=row lane=%s family=%s cells=%zu rssDelta=%lld",
                 entry.engine.c_str(), family.first.c_str(), family.second.first, family.second.second);
      const long long laneRssAfter = coverageRssBytes();
      DSP_DIAG(MEMORY, "catalog probe lane: sweep=row lane=%s rssDelta=%lld rssBytes=%lld", entry.engine.c_str(),
               laneRssAfter >= 0 ? laneRssAfter - laneRssBefore : -1LL, laneRssAfter);
    }
    emitCoverageTimingMark("coverage", "lane=" + entry.engine, laneStart);
  }
  const auto checkableStart = std::chrono::steady_clock::now();
  appendCheckableLaneRowCoverage(out, registry, samples, extentSets);
  emitCoverageTimingMark("coverage", "phase=checkable", checkableStart);
  // The decode-critical op set (DecodeCriticalOps.h): a marker per member row, then the set's per-lane summary, read off
  // the cells the sweep above cached.
  const DecodeCriticalCoverage decodeCritical = computeDecodeCriticalCoverage();
  appendDecodeCriticalMarkerLines(out, std::set<std::string>());
  appendDecodeCriticalSummary(out, decodeCritical);
  // How each lane's covered cells reach the backend. A DELEGATION lane's
  // vendor-primitive coverage (delegated + mapped_translate) is stated apart
  // from what it translates token by token and from native supply.
  for (const auto& entry : registry) {
    std::vector<size_t> counts = routeCounts[entry.engine];
    if (counts.empty()) counts.assign(5, 0);
    out << "COVERAGE_LANE_ROUTES " << entry.engine << " " << laneKindName(entry.traits(entry.accessor).kind)
        << " translated=" << counts[0] << " mapped_translate=" << counts[1] << " delegated=" << counts[2]
        << " native=" << counts[3] << " declined=" << counts[4] << "\n";
  }
  // Op-based delegation (ADR-0155): every row an eager vendor table resolves,
  // DERIVED when it receives its translated inputs from the central region,
  // HAND_WRITTEN when a hand-written helper still serves it.
  std::map<std::string, std::pair<size_t, size_t>> delegationCounts;
  // Phase markers: the census runs deferred vendor helper providers and the
  // build section constructs every row's probe slot, both between the row and
  // identity sweeps, so neither may grow memory unattributed.
  const auto delegationStart = std::chrono::steady_clock::now();
  if (memoryDiag) DSP_DIAG(MEMORY, "catalog coverage phase: delegation census begin rssBytes=%lld", coverageRssBytes());
  appendDelegationCensusRowLines(out, nullptr, &delegationCounts);
  if (memoryDiag) DSP_DIAG(MEMORY, "catalog coverage phase: delegation census end rssBytes=%lld", coverageRssBytes());
  emitCoverageTimingMark("coverage", "phase=delegation", delegationStart);
  for (const auto& entry : delegationCounts)
    out << "COVERAGE_DELEGATION_EAGER_ROUTES " << entry.first << " derived=" << entry.second.first
        << " hand_written=" << entry.second.second << "\n";
  // The dtype answers and their complement, one line kind each (appendDelegationCensusDtypeLines):
  // never appended to COVERAGE_DELEGATION_EAGER itself, whose text tests match to the end of line.
  appendDelegationCensusDtypeLines(out, nullptr);
  // Rows whose registration sample never reaches a program in a family no vendor's samples show as
  // served (DerivedDelegationHelper.h delegationUnservedUnresolvedSamples): the case the
  // DELEGATION_ROW_SAMPLE_UNRESOLVED defect cannot see. The reason is last so it may contain spaces.
  for (const DelegationUnservedSampleEntry& entry : delegationUnservedUnresolvedSamples())
    out << "COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED " << entry.row << " " << entry.kind << " "
        << coverageToken(entry.devices) << " " << entry.reason << "\n";
  appendDelegationDeclineLines(out, nullptr);
  out << "COVERAGE_LANES ";
  for (size_t i = 0; i < registry.size(); ++i) {
    if (i > 0) out << ",";
    out << registry[i].engine;
  }
  out << "\n";
  // No lane owns an op catalog: every op identity is a KernelSpecOpTable
  // row, so there is no backend-only section.
  const auto buildStart = std::chrono::steady_clock::now();
  if (memoryDiag) DSP_DIAG(MEMORY, "catalog coverage phase: build coverage begin rssBytes=%lld", coverageRssBytes());
  out << formatKernelBuildCoverageReport();
  if (memoryDiag) DSP_DIAG(MEMORY, "catalog coverage phase: build coverage end rssBytes=%lld", coverageRssBytes());
  emitCoverageTimingMark("coverage", "phase=build", buildStart);
  const auto identityStart = std::chrono::steady_clock::now();

  size_t primaryCount = 0;
  size_t legacyCount = 0;
  const auto identities = nativeCoverageIdentities(primaryCount, legacyCount);
  std::map<std::string, std::set<std::string>> emittedIdentities, admittedIdentities, suppliedIdentities;
  // Keyed by (engine, identity, cell key): the evidence's cell key is nativeCoverageCellKey over its row,
  // its dtype cell and the type it wrote output 0 at, the key the identity cells below carry.
  const auto observations = centralLaneEvidence();
  ObservedCells observedCells = observedCellStages(observations);
  std::ostringstream exportedObservations;
  for (size_t i = 0; i < observations.size(); ++i) {
    const auto& evidence = observations[i];
    // The evidence's cell key (centralEvidenceCellKey: its row, its dtype cell, the type it wrote output 0 at) is the
    // key the identity cells carry, so the line and the export name the cell the evidence is for.
    const std::string evidenceKey = centralEvidenceCellKey(evidence);
    const bool generated = (evidence.stages & static_cast<uint8_t>(CentralLaneEvidenceStage::GENERATED)) != 0;
    const bool compiled = (evidence.stages & static_cast<uint8_t>(CentralLaneEvidenceStage::COMPILED)) != 0;
    const bool executed = (evidence.stages & static_cast<uint8_t>(CentralLaneEvidenceStage::EXECUTED)) != 0;
    const bool cached = (evidence.stages & static_cast<uint8_t>(CentralLaneEvidenceStage::CACHE_REUSED)) != 0;
    // The one COVERAGE_OBSERVED renderer, shared with formatKernelLaneObservedCoverageReport (ADR-0202).
    out << coverageObservedLine(evidence, evidenceKey);
    if (i > 0) exportedObservations << ',';
    exportedObservations << "{\"lane\":" << coverageJson(evidence.engine) << ",\"identity\":"
        << coverageJson(evidence.identity) << ",\"dtype\":" << coverageJson(evidenceKey)
        << ",\"row\":" << coverageJson(evidence.row) << ",\"inputs\":" << coverageJson(coverageTypeListText(evidence.inputs))
        << ",\"outputs\":" << coverageJson(coverageTypeListText(evidence.outputs)) << ",\"compute\":"
        << coverageJson(nativeCoverageDtypeName(evidence.compute)) << ",\"artifact\":" << coverageJson(evidence.artifact)
        << ",\"generated\":" << (generated ? "true" : "false") << ",\"compiled\":" << (compiled ? "true" : "false")
        << ",\"executed\":" << (executed ? "true" : "false") << ",\"cached\":" << (cached ? "true" : "false") << '}';
  }
  // SUPPLY / DECLINE, counted per engine as their own outcomes over the
  // native denominator's identity x dtype cells (never folded into the
  // admission count or into each other). suppliedIdentities names the
  // identities with at least one SUPPLY cell, stated beside the admitted
  // identities: one identity can be in both (admitted at one dtype, supplied at another).
  // Per engine, with ADR-0200 WU-0.3's runtime agreement: one LaneIdentityTally, the tally
  // formatKernelLaneRuntimeAgreementReport keeps for the lanes it selects.
  std::map<std::string, LaneIdentityTally> laneTallies;
  out << coverageDenominatorLine(primaryCount, legacyCount, identities.size());
  std::ostringstream exportedIdentities;
  std::map<std::pair<std::string, std::string>, CentralProgramEvidence> centralProgramByIdentity;
  bool firstIdentity = true;
  for (const auto& identity : identities) {
    // The identity's artifacts, native dtype mask and row (nativeIdentityFacts), its COVERAGE_NATIVE line by the
    // renderer the row sweep shares.
    const NativeIdentityFacts facts = nativeIdentityFacts(identity);
    const std::string& cpu = facts.cpu;
    const std::string& cuda = facts.cuda;
    const std::string& rowName = facts.rowName;
    out << coverageNativeLine(identity, facts);
    if (!firstIdentity) exportedIdentities << ',';
    firstIdentity = false;
    exportedIdentities << "{\"identity\":" << coverageJson(identity.key)
        << ",\"kind\":" << coverageJson(nativeCoverageKindName(identity))
        << ",\"primary\":" << coverageJson(identity.primary)
        << ",\"nativeCpu\":" << coverageJson(cpu) << ",\"nativeCuda\":" << coverageJson(cuda)
        << ",\"nativeDtypeMask\":" << coverageJson(facts.mask)
        << ",\"nativeDtypeAuthority\":" << coverageJson(identity.legacy ? "NATIVE_DISPATCH_TYPE_LIST" : "NATIVE_INPUT0_DESCRIPTOR")
        // The row's own KernelCategory, so per-backend reports group ops by family
        // from the catalog rather than re-deriving it; NO_ROW when no row names it.
        << ",\"category\":" << coverageJson(identity.row != nullptr ? kernelCategoryName(identity.row->category) : "NO_ROW")
        << ",\"row\":" << coverageJson(rowName) << '}';
    // Even a zero-type selective build must not erase an identity from a lane (identityCoverageKeys).
    const std::vector<CoverageKey> keys = identityCoverageKeys(identity);
    for (const auto& entry : registry) {
      for (const CoverageKey& key : keys) {
        const CachedCoverageCell coverageCell =
            cachedEngineLaneCoverage("identity", identity.key, entry, profiles[entry.engine], identity.row, key,
                                     samples, &identity);
        mergeCentralProgramEvidence(centralProgramByIdentity[{identity.key, key.token}],
                                    coverageCell.centralProgram);
        const LaneCoverageRow& cell = coverageCell.row;
        const auto verdict = cell.verdict;
        const std::string& cause = cell.cause;
        const std::string& reason = cell.reason;
        // The cell's admission, production and evidence flags (nativeLaneCellState, shared with the row sweep's
        // COVERAGE_NATIVE_LANE lines): admission is CENTRAL_TYPED_ADMISSION alone, never a SUPPLY, which is counted
        // in the supplied outcome below, not in the admitted flag or the admitted identities.
        const NativeLaneCellState state =
            nativeLaneCellState(coverageCell, observedCells[{entry.engine, identity.key, key.token}]);
        const bool production = state.production;
        const bool typedProbeVerified = state.typedProbeVerified;
        const bool admitted = state.admitted;
        const bool built = state.built;
        const bool executed = state.executed;
        const bool emitted = state.emitted;
        const bool cached = state.cached;
        if (emitted)
          emittedIdentities[entry.engine].insert(identity.key);
        if (admitted) admittedIdentities[entry.engine].insert(identity.key);
        if (verdict == LaneCoverageVerdict::SUPPLY) suppliedIdentities[entry.engine].insert(identity.key);
        tallyLaneIdentityCell(laneTallies[entry.engine], entry.engine, identity, key, cell);
        // SCALAR_INT/PAIRWISE_INT/BROADCAST_INT opNums are never addressed by number: no Java
        // Op.Type, LegacyOpMapper resolver, NativeOps entry or DynamicShapeSlot wire code reaches
        // them. Their kernels run only through the bitwise declarables, each of which names one
        // kernel through BroadcastIntOpsTuple::custom (ops/declarable/generic/bitwise/*.cpp).
        // Name that declarable so a report credits the cell from the declarable's evidence
        // instead of counting the kernel as unreachable. Only when native has no more specific
        // cause.
        const std::string effectiveCause = nativeLaneEffectiveCause(identity, cause);
        out << coverageNativeLaneLine(entry.engine, identity, key, state, cell, effectiveCause);
        out << "COVERAGE_NATIVE_OBSERVED " << entry.engine << " " << identity.key << " " << key.token
            << " " << emitted << " " << built << " " << executed << " " << cached << "\n";
        // What the probe actually asked (ADR-0141 op-coverage honesty): the
        // operand types of the sample that decided this cell
        // (CachedCoverageCell::probe), so gather's index operand shows its
        // real INT64 binding, every output shows the type the native shape
        // function gave it, and a cell a call form won shows that form's
        // sample. A cell decided before any sample existed (a dtype outside
        // the row's mask, no device profile) was not probed: "probed" is
        // false and both lists are empty.
        const std::string probeInputTypesStr = coverageProbeTypesText(coverageCell.probe.inputs);
        const std::string probeOutputTypesStr = coverageProbeTypesText(coverageCell.probe.outputs);
        if (!firstCell) exportedCells << ',';
        firstCell = false;
        // The dtype a routing rule names for this cell: the base cell, the one resolveInLaneRouteDecision
        // matches at runtime, never the keyed token.
        const std::string routeDtype = key.target == DataType::UNKNOWN ? key.token : nativeCoverageDtypeName(key.base);
        exportedCells << "{\"lane\":" << coverageJson(entry.engine) << ",\"identity\":" << coverageJson(identity.key)
            << ",\"dtype\":" << coverageJson(key.token)
            << ",\"baseDtype\":" << coverageJson(routeDtype)
            << ",\"targetDtype\":" << coverageJson(key.target == DataType::UNKNOWN ? std::string("-") : nativeCoverageDtypeName(key.target))
            << ",\"declared\":" << (identity.row != nullptr ? "true" : "false")
            << ",\"admitted\":" << (admitted ? "true" : "false")
            << ",\"emitted\":" << (emitted ? "true" : "false")
            << ",\"cached\":" << (cached ? "true" : "false")
            << ",\"executed\":" << (executed ? "true" : "false")
            << ",\"executionEvidence\":" << coverageJson(executed ? "PRODUCTION_SUCCESS" : "NOT_OBSERVED")
            << ",\"productionAdmitted\":" << (production ? "true" : "false")
            // The exact typed walk reached its verdict: a typed central admission or the lane's
            // typed native-region supply. Never a claim that a compiler, driver, or execution path
            // ran while producing this report, and not admission by itself: `admitted` above is true
            // for a CENTRAL_TYPED_ADMISSION cell alone, a SUPPLY cell is reported by its verdict.
            << ",\"typedProbeVerified\":" << (typedProbeVerified ? "true" : "false")
            // The verdict that typed walk verified (SUPPLY: the native ownership it verified),
            // NOT_VERIFIED when it reached none.
            << ",\"admissionEvidence\":"
            << coverageJson(typedProbeVerified ? laneCoverageVerdictName(verdict) : "NOT_VERIFIED")
            << ",\"buildVerified\":" << (built ? "true" : "false")
            << ",\"verdict\":" << coverageJson(laneCoverageVerdictName(verdict))
            // How the admitted (or supplied) program reaches the backend: TRANSLATED /
            // MAPPED_TRANSLATE / DELEGATED / NATIVE_SUPPLY, NONE for declines (LaneKind.h).
            << ",\"route\":" << coverageJson(laneRouteClassName(cell.route))
            // ADR-0167 observability: the nd4j.dsp.opLaneRoute rule (if any)
            // the active routing policy applied to this exact (row, dtype,
            // lane) cell, or "DEFAULT" -- next to `route` (which is already
            // policy-aware, since cell.route comes from admitSlot<Lane> via
            // lane.admit, the same function the routing policy gates), so a
            // report consumer can tell a pinned-away cell from a genuinely
            // unsupported one.
            << ",\"routePolicy\":"
            // The rule is keyed by the cell's census identity (declarable/<name> or
            // legacy/<FAMILY>/<opNumber>) first, then by its KernelSpec row name -- the same
            // identity-then-row order resolveInLaneRouteDecision applies at runtime, so the
            // census and the admission gate always agree on which rule a cell carries.
            << coverageJson(identity.row == nullptr
                                ? std::string("DEFAULT")
                                : resolveCoverageCellRoutePolicy(identity.key, identity.row->name, routeDtype,
                                                                 entry.engine))
            << ",\"cause\":" << coverageJson(effectiveCause) << ",\"reason\":" << coverageJson(reason)
            << ",\"probed\":" << (coverageCell.probe.probed ? "true" : "false")
            << ",\"probeInputTypes\":" << coverageJson(probeInputTypesStr)
            << ",\"probeOutputTypes\":" << coverageJson(probeOutputTypesStr) << '}';
      }
      // Per-(identity, lane) RSS sample: the catalog sweep drives admission (and,
      // through it, each MLIR-arith lane's probeEmission -- see TritonKernelExprLane.
      // cpp / CpuKernelExprLane.cpp / VulkanOpLowerings.cpp's pooled-context comments)
      // for every cell above. A real leak or unbounded-growth defect shows up here as
      // RSS climbing with the lane name attached, not just a final OOM with no
      // attribution. Gated behind DSP_DIAG_ENABLED so the extra /proc read never runs
      // when diagnostics are off; never an unconditional print (AGENTS.md: no ad-hoc
      // printf diagnostics).
      if (DSP_DIAG_ENABLED(MEMORY)) {
        memory::MemoryReport report;
        if (memory::MemoryUtils::retrieveMemoryStatistics(report)) {
          DSP_DIAG(MEMORY, "catalog probe sweep: identity=%s lane=%s rssBytes=%lld",
                   identity.key.c_str(), entry.engine.c_str(), static_cast<long long>(report.getRSS()));
        }
      }
    }
  }
  std::ostringstream exportedCentralPrograms;
  bool firstCentralProgram = true;
  size_t centralProgramEntryCount = 0;
  size_t centralProgramUnknownCount = 0;
  for (const NativeCoverageIdentity& identity : identities) {
    for (const CoverageKey& cellKey : identityCoverageKeys(identity)) {
      ++centralProgramEntryCount;
      const auto key = std::make_pair(identity.key, cellKey.token);
      const auto found = centralProgramByIdentity.find(key);
      CentralProgramEvidence evidence;
      if (found != centralProgramByIdentity.end()) evidence = found->second;
      if (!evidence.observed || evidence.inconclusive || evidence.conflicting)
        evidence.reason = evidence.reason.empty() ? "no conclusive central dispatch evidence for this identity/dtype" : evidence.reason;
      const std::string status = centralProgramStatus(evidence);
      if (status == "UNKNOWN") ++centralProgramUnknownCount;
      if (!firstCentralProgram) exportedCentralPrograms << ',';
      firstCentralProgram = false;
      exportedCentralPrograms << "{\"identity\":" << coverageJson(identity.key)
          << ",\"kind\":" << coverageJson(nativeCoverageKindName(identity))
          << ",\"primary\":" << coverageJson(identity.primary)
          << ",\"dtype\":" << coverageJson(cellKey.token)
          << ",\"status\":" << coverageJson(status)
          << ",\"dispatchProfiles\":" << evidence.dispatchProfiles
          << ",\"reason\":" << coverageJson(evidence.reason) << '}';
    }
  }
  std::ostringstream summaries;
  // The actual emission witness: engine -> row names its central emission
  // path generated in this process. Kept on the SAME registry this report
  // reads (recordCentralEmissionWitness only retains registered engines), and
  // reported separately from the admission count above -- admission is not
  // emission.
  // Use the SAME snapshot as the native cells and exact signatures, even
  // when another thread finishes a compilation while the census is formatting.
  const auto witnessByEngine = laneEmissionWitnesses(observations);
  const std::vector<const KernelSpec*> centralRows = KernelSpecRegistry::getInstance().all();
  for (size_t i = 0; i < registry.size(); ++i) {
    const auto& entry = registry[i];
    const LaneIdentityTally& tally = laneTallies[entry.engine];
    const size_t emitted = emittedIdentities[entry.engine].size();
    const size_t supplied = tally.suppliedCells.size();
    const size_t declined = tally.declinedCells.size();
    // Actual emission: the rows this engine's central emission path itself
    // generated (the witness), intersected with this report's central rows --
    // never the admission count, never a native supply.
    const size_t witnessed = laneEmissionWitnessCount(witnessByEngine, entry.engine, centralRows);
    out << "COVERAGE_SUMMARY " << entry.engine << " " << identities.size() << " " << emitted << "\n";
    // The identities this lane admits: a CENTRAL_TYPED_ADMISSION on at least one dtype, never a SUPPLY.
    // The supplied identities are stated beside it, not inside it (the export's suppliedIdentities,
    // and the supplied cells of COVERAGE_LANE_TOTALS below).
    out << "COVERAGE_ADMISSION_SUMMARY " << entry.engine << " " << identities.size() << " "
        << admittedIdentities[entry.engine].size() << "\n";
    // COVERAGE_LANE_TOTALS, COVERAGE_RUNTIME_AGREEMENT and the lane's COVERAGE_RUNTIME_DISAGREEMENT lines, by the
    // renderer formatKernelLaneRuntimeAgreementReport shares (appendLaneTotalsLines).
    appendLaneTotalsLines(out, entry.engine, identities.size(), centralRows.size(), witnessed, tally);
    if (i > 0) summaries << ',';
    summaries << "{\"lane\":" << coverageJson(entry.engine) << ",\"nativeOps\":" << identities.size()
              << ",\"centralRows\":" << centralRows.size()
              << ",\"centralImplementations\":" << emitted
              << ",\"centralTypedAdmissions\":" << admittedIdentities[entry.engine].size()
              << ",\"suppliedIdentities\":" << suppliedIdentities[entry.engine].size()
              << ",\"emittedWitness\":" << witnessed
              << ",\"supplied\":" << supplied << ",\"declined\":" << declined << '}';
  }
  emitCoverageTimingMark("coverage", "phase=identity", identityStart);
  if (DSP_DIAG_ENABLED(MEMORY))
    DSP_DIAG(MEMORY, "catalog coverage report end: rssBytes=%lld reportBytes=%lld exportCellBytes=%lld",
             coverageRssBytes(), static_cast<long long>(out.tellp()), static_cast<long long>(exportedCells.tellp()));
  if (!exportPath.empty()) {
    std::ofstream file(exportPath, std::ios::out | std::ios::trunc);
    if (!file) throw std::runtime_error("cannot open coverage export: " + exportPath);
    file << "{\"schemaVersion\":1,\"primaryCount\":" << primaryCount << ",\"legacyCount\":" << legacyCount
         << ",\"denominator\":" << identities.size() << ",\"identities\":[" << exportedIdentities.str()
         << "],\"cells\":[" << exportedCells.str() << "],\"rowCells\":[" << exportedRowCells.str()
         << "],\"summaries\":[" << summaries.str()
         << "],\"decodeCritical\":" << decodeCriticalCoverageJson(decodeCritical)
         << ",\"observations\":[" << exportedObservations.str()
         << "],\"centralProgramEvidence\":{\"schemaVersion\":1,\"source\":"
         << coverageJson("KernelLaneCoverage.cpp::centralLaneCoverage dispatchSlot(sample).hasProgram before lane admission")
         << ",\"unit\":\"native identity x native descriptor dtype\",\"enumeratedComplete\":true"
         << ",\"fullyClassified\":" << (centralProgramUnknownCount == 0 ? "true" : "false")
         << ",\"entryCount\":" << centralProgramEntryCount << ",\"unknownCount\":" << centralProgramUnknownCount
         << ",\"entries\":[" << exportedCentralPrograms.str() << "]}"
         << ",\"coverageEvidence\":\"CENTRAL_TYPED_ADMISSION\",\"buildVerified\":false}\n";
    file.close();
    if (!file) throw std::runtime_error("cannot finish coverage export: " + exportPath);
  }
  return out.str();
}

// The probe's own wired arity for `row`: minVariadicInputs for a variadicFold
// template row, whose own numInputs stays an unused fixed-arity default
// (KernelSpec.h's variadicFold doc comment), else the row's ordinary fixed
// numInputs. buildKernelCoverageProbeSlot's slot.wiring.numInputs and every
// kernelCoverageProbe* function below share this one derivation, so a
// probe's wiring and its own type/body derivation never disagree about
// which arity they are describing.
int kernelCoverageProbeArity(const KernelSpec* row) {
  if (row == nullptr) return 1;
  return row->variadicFold ? row->minVariadicInputs : row->numInputs;
}

void buildKernelCoverageProbeSlot(const KernelSpec* row, NativeSlot& slot) {
  if (row == nullptr) return;
  sd::ops::DeclarableOp* op = row->descriptorHash != 0
                                   ? sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash)
                                   : nullptr;
  slot.ident.opHash = row->descriptorHash;
  slot.ident.op = op;
  slot.ident.opName = (op != nullptr && op->getOpName() != nullptr) ? *op->getOpName() : row->name;
  slot.legacy.legacyOpType = row->legacyFamily;
  slot.legacy.legacyOpNum = row->legacyOpNum;
  // A NATIVE_FUSED row (e.g. "fused_elementwise_chain/MUL_NO_NAN") is never
  // indexed by hash or legacy tuple (KernelSpecRegistry::add() only indexes
  // CANONICAL/LEGACY rows that way) -- it has no identity of its own at all.
  // The only way any lane ever resolves and admits one in production is
  // through a real "fused_elementwise_chain" invocation: metaOpRow(slot)
  // resolves the slot's *dispatcher* identity (the real declarable op's own
  // opHash/legacyFamily/legacyOpNum), isFusedElementwiseChainRow(spec)
  // matches that dispatcher row, and the central row dispatch composes this
  // member once for every lane: describeMap (RowDispatchSelect.cpp) routes
  // the dispatcher row through kernelspec::describeFusedElementwiseChain,
  // which resolves it by code via KernelSpecRegistry::findFused -- never by name
  // lookup, never through a probe-only shortcut in a shared header
  // (MetaOpTable.h's metaOpRow stays the plain hash/legacy lookup every
  // other row uses). Build this probe slot to look exactly like
  // FusionPass.cpp:1154's commitFusedRun builds a real one-run chain head,
  // so every lane's typed probe reaches that same real path:
  //   - slot.ident/slot.legacy carry the dispatcher op's own identity (not
  //     this member row's, which has none), so metaOpRow(slot) resolves to
  //     the dispatcher row the same way a real "fused_elementwise_chain"
  //     node's slot would.
  //   - slot.fusedChain.isFusedChainHead/fusedChainLength/fusedChainOpCodes
  //     mirror commitFusedRun's own one-member run exactly.
  //   - slot.args.iArgs/numIArgs carry the member code as the chain's arg
  //     layout -- the same iArgs describeMap's fused-chain branch reads
  //     (describeFusedElementwiseChain(spec, s.iArgs.data(), ...)), not
  //     fusedChain.fusedChainOpCodes.
  // Every compiled lane then admits that composed program through
  // kernelspec::admitDispatch (RowDispatchTemplates.h) with its own legality
  // walk over its ExprOp and contract tables. A lane that lacks a primitive
  // the member's program uses declines with that primitive's typed reason;
  // that is a real per-lane gap this probe must surface, not paper over with
  // a shortcut that would have made it look admitted.
  if (row->identity == KernelIdentityKind::NATIVE_FUSED) {
    for (const auto& profile : KernelSpecRegistry::getInstance().fusedBindings()) {
      if (profile.target == row->name) {
        if (const KernelSpec* dispatcher = KernelSpecRegistry::getInstance().find("fused_elementwise_chain")) {
          sd::ops::DeclarableOp* dispatcherOp = dispatcher->descriptorHash != 0
              ? sd::ops::OpRegistrator::getInstance().getOperation(dispatcher->descriptorHash)
              : nullptr;
          slot.ident.opHash = dispatcher->descriptorHash;
          slot.ident.op = dispatcherOp;
          slot.ident.opName = (dispatcherOp != nullptr && dispatcherOp->getOpName() != nullptr)
                                   ? *dispatcherOp->getOpName()
                                   : dispatcher->name;
          slot.legacy.legacyOpType = dispatcher->legacyFamily;
          slot.legacy.legacyOpNum = dispatcher->legacyOpNum;
        }
        slot.fusedChain.isFusedChainHead = true;
        slot.fusedChain.fusedChainLength = 1;
        slot.fusedChain.fusedChainOpCodes[0] = profile.code;
        slot.fusedChain.fusedChainSlots[0] = 0;
        LongType* member = new LongType[1];
        member[0] = static_cast<LongType>(profile.code);
        slot.args.iArgs = member;
        slot.args.numIArgs = 1;
        break;
      }
    }
  }
  // Row-declared IArgs (iArgDefaults: cast's dtype, concat's axis, split's
  // num_splits, ...), placed by iArgIndex: the probe carries exactly the
  // construction arguments the row declares, as a real call built from the
  // row would. A fused-chain member's iArgs (set above) are its chain code.
  if (slot.args.iArgs == nullptr && !row->iArgDefaults.empty()) {
    int numIArgs = 0;
    for (const auto& a : row->iArgDefaults) numIArgs = std::max(numIArgs, a.iArgIndex + 1);
    LongType* iArgs = new LongType[numIArgs]();
    for (const auto& a : row->iArgDefaults)
      if (a.iArgIndex >= 0) iArgs[a.iArgIndex] = static_cast<LongType>(a.defaultValue);
    slot.args.iArgs = iArgs;
    slot.args.numIArgs = numIArgs;
  }
  // An AXIS_TAD row's broadcast dimensions at the default probe extents; a
  // sample built at other extents restates them (buildRowSampleInstance).
  if (slot.args.iArgs == nullptr) {
    const std::vector<LongType> dims = kernelCoverageAxisTadDims(row, ProbeExtents{});
    if (!dims.empty()) {
      slot.args.iArgs = new LongType[dims.size()];
      std::copy(dims.begin(), dims.end(), slot.args.iArgs);
      slot.args.numIArgs = static_cast<int>(dims.size());
    }
  }
  // Row-declared SArgs (sampleStringArgs: einsum's equation), by ordinal.
  if (slot.args.sArgs == nullptr && !row->sampleStringArgs.empty()) {
    const int numSArgs = static_cast<int>(row->sampleStringArgs.size());
    auto* sArgs = new std::string[numSArgs];
    for (int i = 0; i < numSArgs; ++i) sArgs[i] = row->sampleStringArgs[static_cast<size_t>(i)];
    slot.args.sArgs = sArgs;
    slot.args.numSArgs = numSArgs;
  }
  slot.opTraits_ = op != nullptr ? op->getOpDescriptor()->getTraits64() : row->traits;
  slot.targetDeviceId = 0;
  slot.flags.structuralIArgCount = op != nullptr ? op->getOpDescriptor()->getNumberOfStructuralIArgs() : -1;
  slot.wiring.numInputs = kernelCoverageProbeArity(row);
  // A row that states its sample outputs (a transient RowGraph composition row) has one wiring output per entry.
  slot.wiring.numOutputs = !row->sampleOutputShapes.empty() ? static_cast<int>(row->sampleOutputShapes.size())
                           : row->outputs.empty()           ? 1
                                                            : static_cast<int>(row->outputs.size());
  if (slot.wiring.numInputs > 0) {
    slot.wiring.inputSourceIndices = new int[slot.wiring.numInputs];
    for (int i = 0; i < slot.wiring.numInputs; ++i) slot.wiring.inputSourceIndices[i] = -(i + 1);
  }
  if (slot.wiring.numOutputs > 0) {
    slot.wiring.outputSlotIndices = new int[slot.wiring.numOutputs];
    for (int i = 0; i < slot.wiring.numOutputs; ++i) slot.wiring.outputSlotIndices[i] = i;
  }

  // Row-declared scalar tArgs: a typed lowering wrapper that reads
  // slot.args.tArgs[i] (e.g. cpuKernelExprLowers's non-fused path) needs a
  // slot wide enough to hold every ScalarParamSpec::tArgIndex the row
  // declares, seeded with that scalar's own default value (a tArg-group
  // presence is then bound, the group's value scalars filling it). The
  // identity-only slot buildKernelCoverageProbeSlot builds never populates
  // this on its own because none of the lanes' own wrapper categories
  // dereference tArgs without this explicit seeding. A row's declared
  // sampleTArgs replace those defaults: the list binds every tArg-reading
  // scalar (KernelSpec::validate), and an optional scalar's default is the
  // op's own no-tArg meaning, which may be a degenerate sample.
  int numTArgs = 0;
  if (row->sampleTArgs.empty()) {
    for (const auto& scalar : row->scalars) {
      if (scalarReadsTArg(scalar) && scalar.tArgIndex + 1 > numTArgs) numTArgs = scalar.tArgIndex + 1;
    }
  }
  if (numTArgs > 0) {
    double* tArgs = new double[numTArgs];
    for (int i = 0; i < numTArgs; ++i) tArgs[i] = 0.0;
    for (const auto& scalar : row->scalars) {
      if (scalarReadsTArg(scalar) && scalar.tArgIndex >= 0 && scalar.tArgIndex < numTArgs)
        tArgs[scalar.tArgIndex] = scalar.defaultValue;
    }
    slot.args.tArgs = tArgs;
    slot.args.numTArgs = numTArgs;
  } else if (!row->sampleTArgs.empty()) {
    // Row-declared sample TArgs (sampleTArgs), with or without scalar params.
    const int count = static_cast<int>(row->sampleTArgs.size());
    double* tArgs = new double[count];
    for (int i = 0; i < count; ++i) tArgs[i] = row->sampleTArgs[static_cast<size_t>(i)];
    slot.args.tArgs = tArgs;
    slot.args.numTArgs = count;
  }
  // Row-declared BArgs (sampleBArgs), for an op that reads its boolean
  // arguments without a count guard.
  if (!row->sampleBArgs.empty()) {
    const int count = static_cast<int>(row->sampleBArgs.size());
    bool* bArgs = new bool[count];
    for (int i = 0; i < count; ++i) bArgs[i] = row->sampleBArgs[static_cast<size_t>(i)];
    delete[] slot.args.bArgs;
    slot.args.bArgs = bArgs;
    slot.args.numBArgs = count;
  }
}

bool kernelCoverageProbeOutputIsBool(const KernelSpec* row) {
  if (row == nullptr || !row->hasBody) return false;
  // A variadicFold template row's own body stays a permanently-empty
  // ExprGraph (KernelSpec.h's variadicFold doc comment); resolve the
  // concrete row this probe's own wired arity would run before walking its
  // body, the same resolution every lane's structural gate now performs.
  // kernelExprEffectiveRow already returns `row` unchanged when it is not
  // variadicFold, so this is unconditional.
  const KernelSpec* effective = kernelExprEffectiveRow(row, kernelCoverageProbeArity(row));
  if (effective == nullptr) return false;
  const ExprWalkPlan plan = planExprWalk(effective->body);
  if (!plan.ok()) return false;
  return plan.booleanValue[static_cast<size_t>(effective->body.rootIndex())] != 0;
}

namespace {
// Cached immutable legacy wrapper op per (family, opNum) so startup signature synthesis
// and dtype-mask sweeps do not construct/destroy hundreds of LegacyTransformStrictOp +
// OpDescriptor + std::mutex instances per op.
sd::ops::OpDescriptor* cachedLegacyWrapperDescriptor(const KernelSpec* row) {
  if (row == nullptr || row->identity != KernelIdentityKind::LEGACY ||
      row->legacyFamily == graph::LEGACY_NOT_SET || row->legacyOpNum < 0) {
    return nullptr;
  }
  const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(row->legacyFamily)) << 32) |
                       static_cast<uint32_t>(row->legacyOpNum);
  static std::mutex cacheMutex;
  // Intentionally heap-allocated and immortal to avoid static-teardown ordering issues.
  static auto* cache = new std::unordered_map<uint64_t, sd::ops::DeclarableOp*>();
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto it = cache->find(key);
    if (it != cache->end()) {
      return it->second != nullptr ? it->second->getOpDescriptor() : nullptr;
    }
  }
  sd::ops::DeclarableOp* created = graph::newLegacySlotOp(row->legacyFamily, row->legacyOpNum);
  sd::ops::DeclarableOp* canonical = created;
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    auto [it, inserted] = cache->emplace(key, created);
    if (!inserted) {
      canonical = it->second;
    } else {
      created = nullptr;
    }
  }
  delete created;
  return canonical != nullptr ? canonical->getOpDescriptor() : nullptr;
}

DataType legacyConvertedOutputTypeWithDescriptor(sd::ops::OpDescriptor* descriptor,
                                                 const std::vector<DataType>& inputs) {
  if (inputs.empty() || descriptor == nullptr || !descriptor->hasValueInputs()) return DataType::UNKNOWN;
  for (size_t i = 0; i < inputs.size(); ++i)
    if (!descriptor->checkInputMatch(static_cast<int>(i), inputs[i])) return DataType::UNKNOWN;
  static const std::vector<bool> noBArgs;
  const DataType output = sd::ops::pickOutputDataType(*descriptor, 0, inputs[0], inputs, noBArgs);
  if (output == inputs[0] || !DataTypeUtils::isR(output)) return DataType::UNKNOWN;
  return sd::ops::admitOutputDataType(*descriptor, 0, output, inputs[0], inputs) ==
                 sd::ops::OutputDataTypeAdmission::ADMITTED
             ? output
             : DataType::UNKNOWN;
}

// The floating type a LEGACY wrapper that declares VALUE inputs allocates for a call whose input dtypes are
// `inputs`, and converts its input to. UNKNOWN when the wrapper is no such conversion: no wrapper, no VALUE
// inputs, a same-mode wrapper, a floating input that already is the output type, or a call the descriptor refuses.
// DeclarableOp::execute converts every VALUE input to output 0's type before the body runs (ValueInputDtypeGuard).
// The output type is the framework's own allocation rule (DataTypeAdmission.h pickOutputDataType, which
// LegacyTransformStrictOp::calculateOutputShape's pickFloatingType implements). The call is native's only when
// validateDataTypes' two checks hold on it, so both are asked of the wrapper's own descriptor: checkInputMatch at
// every input and admitOutputDataType at output 0. Nothing here names a family or an opNum.
DataType legacyConvertedOutputType(const KernelSpec* row, const std::vector<DataType>& inputs) {
  if (inputs.empty()) return DataType::UNKNOWN;
  return legacyConvertedOutputTypeWithDescriptor(cachedLegacyWrapperDescriptor(row), inputs);
}

// The dtype bits a LEGACY row's wrapper converts to a floating output (legacyConvertedOutputType at every
// kernelDTypeBitNames() dtype). A function of the (family, opNum) tuple only, so built once per tuple; keyed by the
// tuple, never by the row's address, because synthesizeNativeIntegralSignatures reaches it while the row is built.
uint32_t legacyConvertedInputDtypeMask(const KernelSpec* row) {
  if (row == nullptr || row->identity != KernelIdentityKind::LEGACY) return 0;
  static std::mutex cacheMutex;
  static std::map<std::pair<int, int>, uint32_t> cache;
  const std::pair<int, int> key(row->legacyFamily, row->legacyOpNum);
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;
  }
  uint32_t mask = 0;
  sd::ops::OpDescriptor* descriptor = cachedLegacyWrapperDescriptor(row);
  if (descriptor != nullptr && descriptor->hasValueInputs()) {
    std::vector<DataType> singleInput(1, DataType::UNKNOWN);
    for (const auto& bit : kernelDTypeBitNames()) {
      const DataType dt = kernelDTypeBitToDataType(bit.first);
      if (dt == DataType::UNKNOWN) continue;
      singleInput[0] = dt;
      if (legacyConvertedOutputTypeWithDescriptor(descriptor, singleInput) != DataType::UNKNOWN)
        mask |= bit.first;
    }
  }
  std::lock_guard<std::mutex> lock(cacheMutex);
  cache.emplace(key, mask);
  return mask;
}

// The ADR-0166 promotion join over the value operands of `inputs`: positions flagged in
// `skipMask` (a signature's predicateInputs | indexInputs -- a condition read only through
// truthy(), or a coordinate fed only to gather arithmetic) never take part in promotion.
// Falls back to input 0 when every position is skipped.
DataType joinValueOperands(const std::vector<DataType>& inputs, uint32_t skipMask) {
  // No operand (a zero-input generator): nothing to join; the call's own arguments decide its output.
  if (inputs.empty()) return DataType::UNKNOWN;
  DataType joined = DataType::UNKNOWN;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i < 32 && (skipMask & (1u << i)) != 0) continue;
    joined = joined == DataType::UNKNOWN ? inputs[i] : DataTypeUtils::resultType(joined, inputs[i]);
  }
  return joined == DataType::UNKNOWN ? inputs[0] : joined;
}

// One output-type oracle for both overloads below. `representative` is the value dtype the
// branches resolve against: the single-dtype overload passes its swept `dt` (the probe vector's
// non-value positions -- an INT64 index, a BOOL condition -- must not move it), while the vector
// overload passes UNKNOWN and gets the join over the covering signature's value operands.
DataType resolveProbeOutputType(const KernelSpec* row, const std::vector<DataType>& inputs, DataType representative) {
  if (inputs.empty()) return representative;
  if (row == nullptr) return representative != DataType::UNKNOWN ? representative : inputs[0];
  if (kernelCoverageProbeOutputIsBool(row)) return DataType::BOOL;
  // An index reduction writes a position: the INT64 argmax/argmin default their output to,
  // describeReduceContractFor's declaredIndexOutputType when no dArg overrides it.
  if (row->category == KernelCategory::REDUCTION && reduceExpansionIsIndex(row->reduceArgs.expansion))
    return DataType::INT64;
  const KernelDtypeCell cell = kernelCoverageDtypeCell(row);
  // Without a covering signature there is no declared operand roles: join every position.
  DataType joined = representative != DataType::UNKNOWN ? representative : joinValueOperands(inputs, 0);
  // The signature must cover every probed input position, as admitKernelExpr's signatureCovers
  // does: input 0 alone is not the value type for a row whose leading operand is a condition
  // (Where/select carry one signature per value type, each with the same condition mask).
  // A variadicFold template row's own `signatures` stays permanently empty
  // (variadicFold()'s builder never populates the fixed-arity field); the
  // real per-arity signature family lives in variadicSignatures(arity),
  // which kernelExprEffectiveRow resolves into an ordinary `signatures`
  // list (every family at this arity, not just the one it used internally
  // to pick a representative dtype) -- the same list a real call at this
  // arity would be matched against. kernelExprEffectiveRow already returns
  // `row` unchanged when it is not variadicFold, so this is unconditional.
  const KernelSpec* effective = kernelExprEffectiveRow(row, static_cast<int32_t>(inputs.size()));
  if (effective != nullptr) {
    auto resolveFromSignature = [&](const KernelTypeSignature& sig, DataType& out) -> bool {
      if (sig.inputs.empty() || sig.inputs.size() > inputs.size()) return false;
      for (size_t i = 0; i < sig.inputs.size(); ++i) {
        if ((sig.inputs[i] & kernelDTypeBit(inputs[i])) == 0 || (sig.sameInputTypes && inputs[i] != inputs[0]))
          return false;
      }
      if (sig.outputRule == KernelOutputRule::SAME_AS_INPUT0) {
        out = inputs[0];
        return true;
      }
      // This signature declares which positions are predicates/indices; only its value
      // operands promote.
      const DataType sigJoined = representative != DataType::UNKNOWN
          ? representative : joinValueOperands(inputs, sig.predicateInputs | sig.indexInputs);
      if ((sig.output & kernelDTypeBit(sigJoined)) != 0) {
        out = sigJoined;
        return true;
      }
      // An independently templated output the joined dtype is not legal for: a float-output op
      // over an integer/bool input allocates DataTypeUtils::pickFloatingType(X) (reduce_mean,
      // reduce_variance, summarystats), the default float type.
      const DataType floating = DataTypeUtils::pickFloatingType(sigJoined);
      if ((sig.output & kernelDTypeBit(floating)) != 0) {
        out = floating;
        return true;
      }
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((sig.output & bit.first) != 0) {
          out = kernelDTypeBitToDataType(bit.first);
          return true;
        }
      }
      return false;
    };
    DataType resolved = DataType::UNKNOWN;
    for (const auto& sig : effective->signatures) {
      if (resolveFromSignature(sig, resolved)) return resolved;
    }
    // Check native FP8-legalized signatures in the exact order kernelSpecContractReport()
    // appends them, so FP8 calls (e.g. Log1p on FLOAT8) resolve identically to Java.
    // Every derived signature from nativeLegalizedContractSignatures() either pins at least
    // one input to KDT_FP8_TYPES or leaves inputs identical to an own signature already checked
    // above, so non-FP8 calls can never match and skip the FP8 legalization oracle completely.
    bool anyFp8Input = false;
    for (const DataType dt : inputs) {
      if ((kernelDTypeBit(dt) & static_cast<uint32_t>(KDT_FP8_TYPES)) != 0) {
        anyFp8Input = true;
        break;
      }
    }
    if (anyFp8Input) {
      for (const auto& sig : nativeLegalizedContractSignatures(effective)) {
        if (resolveFromSignature(sig, resolved)) return resolved;
      }
    }
  }
  // No signature covers this call -- most often a body-less structural row
  // with no `signatures` at all (the loss family, xw_plus_b,
  // kv_scatter_dynamic, evaluate_reduction_shape, forward convolutions'
  // _bp siblings). Resolve the output from the native descriptor's own
  // independent admission rule (sd::ops::admitOutputDataType,
  // DataTypeAdmission.h) instead of silently returning `joined` unchanged,
  // which falsely rejects every independently-typed output once compared
  // against the real output mask (NativeTypePolicy.h's cell doc comment).
  if (cell.isOutput) return joined;  // the cell IS the output: joined is already the real call's output.
  sd::ops::DeclarableOp* op =
      row->descriptorHash != 0 ? sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash) : nullptr;
  if (op == nullptr && row->identity == KernelIdentityKind::LEGACY) {
    // A LEGACY row has no descriptor hash; its native op is the (family, opNum) wrapper. A wrapper that converts a
    // VALUE input to a floating output (LegacyTransformStrictOp: any input, ALL_FLOATS out) writes that float, not
    // the input's own type (legacyConvertedOutputType). Every other wrapper keeps `joined`, as before.
    const DataType converted = legacyConvertedOutputType(row, inputs);
    return converted != DataType::UNKNOWN ? converted : joined;
  }
  if (op == nullptr || op->getOpDescriptor() == nullptr) return joined;
  sd::ops::OpDescriptor& descriptor = *op->getOpDescriptor();
  // Same-mode: output 0 equals input 0's dtype, the operand validateDataTypes
  // itself compares it against (DeclarableOp.cpp), whichever position the cell
  // is. Inherit: the output must be one of the call's input dtypes, which
  // `joined` is when every input shares it, or the ADR-0166 join of them
  // otherwise. Same order as admitOutputDataType (same-mode, then inherit,
  // then checkOutputMatch).
  if (descriptor.isSameMode()) return inputs[0];
  if (descriptor.isInherit(0)) return joined;
  // Independent output: joined itself when the op's own output mask admits it,
  // else the widened floating type (DataTypeUtils::pickFloatingType: joined
  // when already floating, else the default float type), else the op's own
  // fixed output type (kv_scatter_dynamic's FLOAT32 status,
  // evaluate_reduction_shape's INT64) -- the first type the output mask admits.
  if (descriptor.checkOutputMatch(0, joined)) return joined;
  const DataType floating = DataTypeUtils::pickFloatingType(joined);
  if (descriptor.checkOutputMatch(0, floating)) return floating;
  for (const auto& bit : kernelDTypeBitNames()) {
    const DataType candidate = kernelDTypeBitToDataType(bit.first);
    if (candidate != DataType::UNKNOWN && descriptor.checkOutputMatch(0, candidate)) return candidate;
  }
  return joined;
}
}  // namespace

// Resolves over the REAL per-position input dtype vector a caller actually has (e.g.
// kernelSpecResolveOutputTypeCode's JNI query): the covering signature's value operands are
// joined per ADR-0166. See the declaration in KernelLaneCoverage.h for the full contract.
DataType kernelCoverageProbeOutputType(const KernelSpec* row, const std::vector<DataType>& inputs) {
  return resolveProbeOutputType(row, inputs, DataType::UNKNOWN);
}

// The swept-dtype oracle: the same resolver with `dt` as the representative value dtype, so the
// probe vector's non-value positions (an INT64 index, a BOOL condition) never move it.
DataType kernelCoverageProbeOutputType(const KernelSpec* row, DataType dt) {
  if (row == nullptr) return dt;
  return resolveProbeOutputType(row, kernelCoverageProbeInputTypes(row, dt, kernelCoverageProbeArity(row)), dt);
}

namespace {
// The scalar tArg 0 a legacy scalar row's coverage sample stands for: a plain
// whole number every integer storage type holds exactly (so an integer cell
// keeps its same-dtype scalar) but a bool does not (so a bool cell binds the
// widened DOUBLE scalar a real plan binds for it).
constexpr double kCoverageProbeScalarTArg = 2.0;
}  // namespace

std::vector<DataType> kernelCoverageProbeInputTypes(const KernelSpec* row, DataType dt, int numInputs) {
  const int n = numInputs > 0 ? numInputs : kernelCoverageProbeArity(row);
  // A zero-input row (a generator: tri) has no operand position at all: its dtype cell is output 0
  // (kernelCoverageDtypeCell), never a phantom input. A null row probes one operand (kernelCoverageProbeArity).
  std::vector<DataType> types(static_cast<size_t>(n > 0 ? n : 0), dt);
  if (row == nullptr || n <= 0) return types;
  // The row's own dtype cell (kernelCoverageDtypeCell, NativeTypePolicy.h):
  // when it names an input position, that position keeps the swept `dt` by
  // definition and is never reconsidered below -- every OTHER position
  // (including position 0 when it is not the cell) resolves the same way
  // positions 1+ always did. When the cell is the output instead (no input
  // position special), every input position resolves independently below.
  const KernelDtypeCell cell = kernelCoverageDtypeCell(row);
  const int cellIndex = cell.isOutput ? -1 : cell.index;
  // A variadicFold template row's own `signatures` stays permanently empty;
  // resolve the concrete per-arity row (same as kernelCoverageProbeOutputType
  // above) so the union below sees the real signature families at `n`.
  // kernelExprEffectiveRow already returns `row` unchanged when it is not
  // variadicFold, so this is unconditional.
  const KernelSpec* effective = kernelExprEffectiveRow(row, n);
  // Union, per input position, of every described signature's legal mask at
  // that position. A row with no signatures at all (every DATA_MOVEMENT/
  // REDUCTION/NORMALIZATION/MATMUL row with no ExprGraph body -- gather,
  // gather_nd, embedding_lookup, scatter_add, matmul's B operand, a norm's
  // gamma/beta/mean/var, ...) leaves every position's mask at 0, which is
  // intentional: those positions fall through to the native-descriptor
  // derivation below instead of silently defaulting to the swept `dt`.
  //
  // A signature is a joint operand tuple (ADR-0161), so when exactly one
  // signature admits `dt` at the cell position that signature alone answers
  // every position it declares: conv2d's quantized (U8|I8, I8) -> F32 must
  // never be unioned with its floating (T, T) -> T into a weight mask the
  // swept U8 is not in. Zero or several cell-position matches keep the
  // union of every signature, unchanged. No signature can be singled out
  // this way when the cell is the output (cellIndex < 0): the union-of-every-
  // signature branch runs instead.
  std::vector<uint32_t> unionMask(types.size(), 0);
  if (effective != nullptr) {
    const uint32_t sweptBit = kernelDTypeBit(dt);
    const KernelTypeSignature* sole = nullptr;
    int matches = 0;
    if (cellIndex >= 0) {
      for (const auto& sig : effective->signatures) {
        if (static_cast<size_t>(cellIndex) < sig.inputs.size() && (sig.inputs[cellIndex] & sweptBit) != 0) {
          sole = &sig;
          ++matches;
        }
      }
    }
    if (matches == 1) {
      for (size_t i = 0; i < types.size() && i < sole->inputs.size(); ++i) unionMask[i] = sole->inputs[i];
    } else {
      for (const auto& sig : effective->signatures) {
        for (size_t i = 0; i < types.size() && i < sig.inputs.size(); ++i) unionMask[i] |= sig.inputs[i];
      }
    }
  }
  uint32_t dtBit = 0;
  for (const auto& bit : kernelDTypeBitNames()) {
    if (kernelDTypeBitToDataType(bit.first) == dt) {
      dtBit = bit.first;
      break;
    }
  }
  // Resolved once, reused for every signature-unconstrained position below
  // -- never re-resolved per position.
  sd::ops::DeclarableOp* op =
      row->descriptorHash != 0 ? sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash) : nullptr;
  for (size_t i = 0; i < types.size(); ++i) {
    if (cellIndex >= 0 && i == static_cast<size_t>(cellIndex)) continue;  // the cell: keeps the swept dt.
    // A literal-pinned operand (literalIntInput without atProbeDType) is bound at
    // its own fixed dtype in every cell -- the same binding the harness builds.
    const LiteralIntInputSpec* pinned = nullptr;
    for (const auto& lit : row->literalIntInputs)
      if (lit.operandIndex == static_cast<int>(i) && !lit.atProbeDType) pinned = &lit;
    if (pinned != nullptr) {
      types[i] = pinned->dtype;
      continue;
    }
    // The row's own declared index/shape operand (gather's indices,
    // scatter_nd's desired-output-shape operand): native's INT64-by-default
    // convention, resolved here from the row's own IndexMovement plus its
    // KExpr signature mask alone -- never from a native OpDescriptor. A
    // transient row's descriptorHash is a synthetic value no real op is ever
    // registered under (assignSyntheticDescriptorHash,
    // TransientElementwiseRow.cpp), so `op` below is always null for one and
    // the native-descriptor-backed resolution further down never runs; a
    // real op's row never sets a signature mask on this position in the
    // first place (categoryRow()'s INDIRECT rows carry no KExpr signatures),
    // so this branch only ever fires for a signature-declaring row with no
    // native descriptor to ask, and leaves every other row's resolution
    // unchanged.
    const bool isIndexOrShapeOperand =
        row->sourceCoordKind == SourceCoordKind::INDIRECT &&
        (row->indexMovement.indexOperand == static_cast<int>(i) ||
         row->indexMovement.shapeOperand == static_cast<int>(i));
    if (isIndexOrShapeOperand && unionMask[i] != 0) {
      const uint32_t int64Bit = kernelDTypeBit(DataType::INT64);
      uint32_t chosen = (unionMask[i] & int64Bit) != 0 ? int64Bit : 0;
      if (chosen == 0)
        for (const auto& bit : kernelDTypeBitNames())
          if ((unionMask[i] & bit.first) != 0) {
            chosen = bit.first;
            break;
          }
      types[i] = kernelDTypeBitToDataType(chosen);
      continue;
    }
    if (unionMask[i] != 0) {
      // The row's own KExpr signatures constrain this position (a joint
      // operand tuple native's per-position lists cannot state): dt when legal
      // there, else the single legal bit when exactly one exists (select/
      // where's BOOL-only condition operand). The choice stands only when
      // native itself accepts it at this position; otherwise native's own
      // per-position list decides below, so the probe never builds a call
      // native rejects on a non-swept operand (identity_bp's float-only
      // gradient beside an integer x).
      if (!(dtBit != 0 && (unionMask[i] & dtBit) != 0)) {
        uint32_t only = 0;
        int count = 0;
        for (const auto& bit : kernelDTypeBitNames()) {
          if ((unionMask[i] & bit.first) != 0) {
            ++count;
            only = bit.first;
          }
        }
        if (count == 1) types[i] = kernelDTypeBitToDataType(only);
      }
      if (op == nullptr || op->getOpDescriptor() == nullptr ||
          sd::ops::mayAdmitLegalizedInputDataType(*op->getOpDescriptor(), static_cast<int>(i), types[i]))
        continue;
      types[i] = dt;
    }
    // No KExpr signature constrains this position at all: ask the row's own
    // resolved native OpDescriptor what this position actually accepts,
    // never the uniform swept `dt` -- e.g. gather's index operand (native
    // requires ALL_INTS there regardless of the data dtype being swept;
    // binding it to a float `dt` synthesizes an invocation production never
    // allows and used to report a false PRODUCTION_DECLINE for an
    // admissible row/dtype).
    if (op == nullptr) continue;  // no native descriptor to consult; dt stands.
    std::vector<DataType> legal;
    for (const auto& bit : kernelDTypeBitNames()) {
      const DataType candidate = kernelDTypeBitToDataType(bit.first);
      if (candidate == DataType::UNKNOWN) continue;
      if (sd::ops::mayAdmitLegalizedInputDataType(*op->getOpDescriptor(), static_cast<int>(i), candidate))
        legal.push_back(candidate);
    }
    // The FP8 storages are the vocabulary's last bits (KDT_F8, KDT_F8_E5M2), so they decide only a position no other
    // type is legal at (modelopt_fp8_linear's E4M3 weight, modelopt_nvfp4_linear's E4M3 block scales).
    if (legal.empty()) continue;  // nothing legal found; dt stands as an inspectable mismatch.
    if (isIndexOrShapeOperand) {
      // Native's own index/shape-operand convention: INT64 by default
      // (gather.cpp's indices, scatter_nd's desired-output-shape operand),
      // never the swept `dt`.
      types[i] = std::find(legal.begin(), legal.end(), DataType::INT64) != legal.end() ? DataType::INT64
                                                                                       : legal.front();
      continue;
    }
    if (std::find(legal.begin(), legal.end(), dt) != legal.end()) {
      types[i] = dt;  // ordinary same-dtype sibling operand: preserve prior behavior.
      continue;
    }
    // Multiple legal types, none matching the swept `dt`: the legal set's
    // first bit in kernelDTypeBitNames order -- a stable, inspectable
    // default rather than silently guessing `dt`.
    types[i] = legal.front();
  }
  // A legacy SCALAR / SCALAR_BOOL op's scalar operand (input 1) is not an
  // independent operand: production binds one tensor and reads the scalar from
  // tArg 0, typing it through bindKernelExprTArgInputs (ADR-0140: x's type when x
  // is floating or holds the tArg exactly, else a widened DOUBLE). The probe
  // asks the same function for the same tuple, so the sample and a real plan can
  // never disagree about it -- a bool x against kCoverageProbeScalarTArg binds
  // the widened (BOOL, DOUBLE) tuple the same-dtype sibling above would hide.
  if (n == 2 && types.size() == 2 && kernelDTypeBit(types[0]) != 0 && row->numInputs == 2 && !row->variadicFold &&
      (row->legacyFamily == graph::LEGACY_SCALAR || row->legacyFamily == graph::LEGACY_SCALAR_BOOL)) {
    const double probeScalar = kCoverageProbeScalarTArg;
    const KernelExprTArgInputs bound = bindKernelExprTArgInputs(row, {types[0]}, types[0], &probeScalar, 1);
    if (bound.types.size() == 1) types[1] = bound.types[0];
  }
  return types;
}

// LEGACY-identity row (fusedMemberLegacySpec family, legacyRow()/
// legacyScalarRow()/legacyPairwiseRow()/legacyBroadcastRow() callers) has
// descriptorHash == 0 by construction -- no OpDescriptor to probe. Every op
// registered under one SD_COVERAGE_LEGACY(...) family line above shares
// that line's own op_macros_*.h-derived type list (identity.dtypes), so the
// native mask is keyed by family code alone and built once from the same
// single-source table nativeCoverageIdentities() already parses -- never a
// second hand-authored dtype list.
static uint32_t legacyFamilyNativeDtypeMask(int legacyFamily) {
  static const std::map<int, uint32_t> table = [] {
    std::map<int, uint32_t> result;
    forEachNativeLegacyFamily([&](const char*, int code, const char*, const char* nativeTypes) {
      if (code == graph::LEGACY_NOT_SET) return;
      uint32_t mask = 0;
      for (const auto& dtypeEntry : legacyCoverageDtypesCached(nativeTypes))
        for (const auto& bit : kernelDTypeBitNames())
          if (kernelDTypeBitToDataType(bit.first) == dtypeEntry.first) mask |= bit.first;
      result[code] = mask;
    });
    return result;
  }();
  const auto found = table.find(legacyFamily);
  return found == table.end() ? 0 : found->second;
}

uint32_t evaluateNativeDtypeMask(const KernelSpec& row, NativeDtypeMaskQuestion& question) {
  question = NativeDtypeMaskQuestion{};
  question.descriptorHash = row.descriptorHash;
  if (row.descriptorHash == 0) {
    if (row.identity != KernelIdentityKind::LEGACY) return 0;
    // The family's loop list is the dispatch set. The wrapper's own VALUE-input conversion (an integer or bool x
    // cast to z's float type before the float-only loop) admits further dtypes the list never names (legacy
    // TRANSFORM_STRICT: SD_FLOAT_TYPES). Union, never narrower. Both read the (family, opNum) tuple only.
    question.source = NativeDtypeMaskQuestion::Source::LEGACY;
    question.legacyFamily = row.legacyFamily;
    question.legacyOpNum = row.legacyOpNum;
    return legacyFamilyNativeDtypeMask(row.legacyFamily) | legacyConvertedInputDtypeMask(&row);
  }
  sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(row.descriptorHash);
  if (op == nullptr || op->getOpDescriptor() == nullptr) return 0;
  // A dtype is admitted when native accepts the exact call the sample builds for it (evaluateNativeRowSampleOutputType:
  // native's shape function plus validateDataTypes' input and output checks on that call's real types).
  //
  // The native mask is the op's own, so the sample is the op's registered row's. A row that is not that one is a
  // resolved program (internProgramSpec) or a view of the registered row: its copy, carrying the PROGRAM's operand
  // list (describeBlockRearrange's one-operand gather for batch_to_space's (data, crop) call; the color-space,
  // crop_and_resize, bitcast and variadic-passthrough bodies likewise restate numInputs). A sample built from that
  // list is not a call the op takes: its shape function reads operands the list no longer has, every dtype was
  // refused, and admission fell back to the hand mask after thirteen thrown probes per interned program.
  //
  // Built once per op, keyed by its descriptor hash, and holding the registered row's name with the mask. Never keyed
  // by an address: the asked row may be a copy or a program whose storage dies, and a later row built at that address
  // would be answered with its mask. Only a mask derived from the op's registry row is stored, so a hash enters the
  // memo only once that row exists, and the registry never rebinds a descriptor hash (KernelSpecRegistry::add
  // refuses a second one). The memo is read before the registry: a known op is answered without touching it, so a
  // caller that holds the registry's non-recursive mutex never waits on itself here (KernelSpec.cpp's indexReport).
  static std::mutex cacheMutex;
  static std::unordered_map<LongType, std::pair<std::string, uint32_t>> cache;
  {
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto found = cache.find(row.descriptorHash);
    if (found != cache.end()) {
      question.source = NativeDtypeMaskQuestion::Source::REGISTERED;
      question.rowName = found->second.first;
      return found->second.second;
    }
  }
  const KernelSpec* registered = KernelSpecRegistry::getInstance().find(row.descriptorHash);
  if (registered != nullptr) {
    question.source = NativeDtypeMaskQuestion::Source::REGISTERED;
    question.rowName = registered->name;
    uint32_t mask = 0;
    for (const auto& bit : kernelDTypeBitNames()) {
      const DataType dt = kernelDTypeBitToDataType(bit.first);
      if (dt == DataType::UNKNOWN) continue;
      NativeSampleCallIdentity call;
      if (evaluateNativeRowSampleOutputType(*registered, dt, call) != DataType::UNKNOWN) mask |= bit.first;
    }
    std::lock_guard<std::mutex> lock(cacheMutex);
    return cache.emplace(row.descriptorHash, std::make_pair(registered->name, mask)).first->second.second;
  }
  // No registry row stands for the op yet (the row is being built for it): the asked row's own samples, whose content
  // can still move, so never memoized and named by each swept dtype's call.
  question.source = NativeDtypeMaskQuestion::Source::UNREGISTERED;
  question.rowName = row.name;
  uint32_t mask = 0;
  for (const auto& bit : kernelDTypeBitNames()) {
    const DataType dt = kernelDTypeBitToDataType(bit.first);
    if (dt == DataType::UNKNOWN) continue;
    NativeSampleCallIdentity call;
    if (evaluateNativeRowSampleOutputType(row, dt, call) != DataType::UNKNOWN) mask |= bit.first;
    question.calls.push_back(std::move(call));
  }
  return mask;
}

uint32_t kernelCoverageNativeDtypeMask(const KernelSpec* row) {
  if (row == nullptr) return 0;
  NativeDtypeMaskQuestion question;
  return evaluateNativeDtypeMask(*row, question);
}

namespace {
// Per input position of a declarable row: the dtype bits the one-dimensional sweep binds there,
// over every dtype the row is swept at (the sample builder's own typing: the derived operand
// types, then the row's literal operand types), and the bits native's descriptor admits there.
// sweptMixed[i * positions + j] (i < j) is set when some probe types the two positions
// differently.
struct OperandDtypeSpace {
  std::vector<uint32_t> bound;
  std::vector<uint32_t> admitted;
  std::vector<char> sweptMixed;
};

// Throws what the row's operand typing throws.
OperandDtypeSpace operandDtypeSpace(const KernelSpec* row, sd::ops::OpDescriptor* descriptor, int arity) {
  const size_t positions = static_cast<size_t>(arity);
  OperandDtypeSpace space;
  space.bound.assign(positions, 0);
  space.admitted.assign(positions, 0);
  space.sweptMixed.assign(positions * positions, 0);
  const uint32_t swept = effectiveKernelSpecDtypes(row);
  for (const auto& bit : kernelDTypeBitNames()) {
    if ((swept & bit.first) == 0) continue;
    const DataType dt = kernelDTypeBitToDataType(bit.first);
    if (dt == DataType::UNKNOWN) continue;
    std::vector<DataType> types = kernelCoverageProbeInputTypes(row, dt, arity);
    for (const auto& lit : row->literalIntInputs)
      if (lit.operandIndex >= 0 && static_cast<size_t>(lit.operandIndex) < types.size())
        types[static_cast<size_t>(lit.operandIndex)] = lit.dtype;
    const size_t typed = std::min(positions, types.size());
    for (size_t i = 0; i < typed; ++i) {
      space.bound[i] |= kernelDTypeBit(types[i]);
      for (size_t j = i + 1; j < typed; ++j)
        if (types[i] != types[j]) space.sweptMixed[i * positions + j] = 1;
    }
  }
  for (size_t i = 0; i < positions; ++i) {
    for (const auto& bit : kernelDTypeBitNames()) {
      const DataType dt = kernelDTypeBitToDataType(bit.first);
      if (dt != DataType::UNKNOWN && sd::ops::mayAdmitLegalizedInputDataType(*descriptor, static_cast<int>(i), dt))
        space.admitted[i] |= bit.first;
    }
  }
  return space;
}

}  // namespace

// KernelSpecConsistency.h. Static: reads descriptors and the probe's own operand typing, builds no
// sample and emits nothing.
std::string formatDtypeSweepGapReport() {
  std::ostringstream out;
  size_t gapRows = 0;
  size_t gapOperandDtypes = 0;
  size_t pairGapRows = 0;
  size_t pairGapPositionPairs = 0;
  size_t pairGapAdmittedMixed = 0;
  const auto bitCount = [](uint32_t mask) {
    size_t count = 0;
    for (; mask != 0; mask &= mask - 1) ++count;
    return count;
  };
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || row->descriptorHash == 0) continue;
    sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash);
    if (op == nullptr || op->getOpDescriptor() == nullptr) continue;
    sd::ops::OpDescriptor* descriptor = op->getOpDescriptor();
    const int arity = kernelCoverageProbeArity(row);
    if (arity <= 0) continue;
    // What the sweep binds at each input position, whether it ever binds two positions to
    // different dtypes in one probe, and what native's descriptor admits at each position.
    const size_t positions = static_cast<size_t>(arity);
    OperandDtypeSpace space;
    try {
      space = operandDtypeSpace(row, descriptor, arity);
    } catch (const std::exception& e) {
      // One row whose operand typing cannot be derived does not hide every other row's line.
      out << "DTYPE_SWEEP_GAP_ERROR " << row->name << ' ' << e.what() << '\n';
      continue;
    }
    const std::vector<uint32_t>& bound = space.bound;
    const std::vector<uint32_t>& admitted = space.admitted;
    const std::vector<char>& sweptMixed = space.sweptMixed;
    std::string gaps;
    for (size_t i = 0; i < positions; ++i) {
      std::string missing;
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((admitted[i] & bit.first) == 0 || (bound[i] & bit.first) != 0) continue;
        missing += (missing.empty() ? "" : ",") + bit.second;
        ++gapOperandDtypes;
      }
      if (!missing.empty()) gaps += " input" + std::to_string(i) + "=" + missing;
    }
    if (!gaps.empty()) {
      out << "DTYPE_SWEEP_GAP " << row->name << gaps << '\n';
      ++gapRows;
    }
    // Operand pairs: two positions whose descriptor types admit a mixed pair (one dtype at one
    // position, a different one at the other) that no probe of this row ever binds mixed. The
    // sweep is one-dimensional -- one dtype cell per probe, every other operand derived from it --
    // so a row's mixed-operand typing (promotion, widening, the output rule) is not exercised by
    // the gate. One line per row: the position pairs and how many mixed dtype pairs they admit.
    std::string pairs;
    size_t rowAdmittedMixed = 0;
    for (size_t i = 0; i < positions; ++i) {
      for (size_t j = i + 1; j < positions; ++j) {
        if (sweptMixed[i * positions + j] != 0) continue;
        const size_t mixed =
            bitCount(admitted[i]) * bitCount(admitted[j]) - bitCount(admitted[i] & admitted[j]);
        if (mixed == 0) continue;
        pairs += (pairs.empty() ? "" : ",") + std::to_string(i) + "x" + std::to_string(j);
        rowAdmittedMixed += mixed;
        ++pairGapPositionPairs;
      }
    }
    if (!pairs.empty()) {
      out << "DTYPE_PAIR_SWEEP_GAP " << row->name << " inputs=" << pairs << " admittedMixedPairs=" << rowAdmittedMixed
          << '\n';
      ++pairGapRows;
      pairGapAdmittedMixed += rowAdmittedMixed;
    }
  }
  out << "DTYPE_SWEEP_GAP_TOTAL rows=" << gapRows << " operandDtypes=" << gapOperandDtypes << '\n';
  out << "DTYPE_PAIR_SWEEP_GAP_TOTAL rows=" << pairGapRows << " positionPairs=" << pairGapPositionPairs
      << " admittedMixedPairs=" << pairGapAdmittedMixed << '\n';
  return out.str();
}

// OperandTypeSample.h. Every (row, input position, dtype) DTYPE_SWEEP_GAP lists is one retyped
// call here: built, kept only when native accepts it, and put through every registered lane's
// admission. A row whose output type an integer argument selects is not retyped here: each of its
// (base type, target type) pairs is a census key of its own (coverageKeysOf) and so a main COVERAGE
// cell; its retyped inputs are compared with the cell of its default call (defaultCallKey). Admission ends in the lane's emission probe (EmissionProbe.h), so each lane cell is a real
// dry-run emission; the caller decides when that cost is paid. A lane admits a call only through its own
// typed translation (CENTRAL_TYPED_ADMISSION): a call it runs as a native region (SUPPLY) is reported in
// `supplied` and, like a decline, is a line of its own unless its base cell already says the same.
std::string formatOperandDtypeCensusReport() {
  registerBuiltinKernelSpecs();
  (void)ensureArtifactExportLanesRegistered();
  ensureCatalogBackendProfilesRegistered();
#ifdef SD_TPU
  sd::graph::ensureStableHloLaneTables();
#endif
  const auto registry = registeredLaneTables();
  std::map<std::string, std::vector<DeviceProfile>> profiles;
  for (const auto& entry : registry) profiles[entry.engine] = coverageDeviceProfiles(entry.engine);
  LaunchContext::defaultContext();
  const std::string fingerprint = coverageSweepFingerprint(registry, profiles);
  // A pure function of the row sweep's own static inputs, so it is kept the same way: once per
  // fingerprint, for the kRetainedCoverageFingerprints most recently computed ones (a routing
  // rule set and cleared again finds the report it had).
  static std::mutex reportMutex;
  static std::map<std::string, std::string> reports;
  static std::deque<std::string> computedOrder;  // oldest first
  {
    std::lock_guard<std::mutex> lock(reportMutex);
    const auto found = reports.find(fingerprint);
    if (found != reports.end()) return found->second;
  }
  syncCoverageCellCache(fingerprint);

  std::ostringstream out;
  size_t rows = 0;
  size_t calls = 0;
  size_t nativeRejected = 0;
  size_t laneCells = 0;
  size_t admitted = 0;
  size_t supplied = 0;
  size_t declines = 0;
  size_t inheritedDeclines = 0;
  size_t errors = 0;
  // A lane serves a call it admits: its own typed tables translate the whole program
  // (CENTRAL_TYPED_ADMISSION). Native supply is the lane running the call's native op as a native region,
  // never admission, so a supplied cell is a call the lane does not serve -- as a retyped call and as the
  // base cell it is compared with.
  const auto servedByLane = [](LaneCoverageVerdict verdict) {
    return verdict == LaneCoverageVerdict::CENTRAL_TYPED_ADMISSION;
  };
  // The row sweep's own samples, for the base cells the retyped cells are compared against.
  std::map<std::pair<std::string, DataType>, SlotDescriptor> baseSamples;
  // centralLaneCoverage binds each coverage profile to the sample it admits.
  const DeviceProfile sampleDevice;
  // One retyped call native accepts, on every registered lane. `position` names what the call
  // retypes, as its line spells it: "input<i>=<DTYPE>". `baseKey` is the cell of the call it retypes.
  const auto admitOnEveryLane = [&](const KernelSpec* row, const SlotDescriptor& sample, const CoverageKey& baseKey,
                                    const std::string& position) {
    const DataType base = baseKey.base;
    for (const auto& entry : registry) {
      const std::vector<DeviceProfile>& engineProfiles = profiles[entry.engine];
      // centralLaneCoverage admits the sample filed under (row, dtype cell); filing the
      // retyped sample there runs the row sweep's exact admission on the retyped call.
      std::map<std::pair<std::string, DataType>, SlotDescriptor> retypedSamples;
      retypedSamples.emplace(std::make_pair(row->name, base), sample);
      bool production = false;
      CentralProgramEvidence evidence;
      const LaneCoverageRow cell = engineLaneCoverage(entry, engineProfiles, row, base, baseKey.token, retypedSamples,
                                                      production, nullptr, nullptr, evidence);
      ++laneCells;
      if (servedByLane(cell.verdict)) {
        ++admitted;
        continue;
      }
      // Not admitted: declined, or supplied. A supply is counted on its own (`supplied`) and is then
      // compared with the base cell exactly as a decline is, so a call the lane admits at its base dtype
      // and runs as a native region once an operand is retyped gets its own line instead of being hidden
      // as a supply.
      if (cell.verdict == LaneCoverageVerdict::SUPPLY) ++supplied;
      const CachedCoverageCell baseCell =
          cachedEngineLaneCoverage("row", row->name, entry, engineProfiles, row, baseKey, baseSamples, nullptr);
      // The cell the retyped call is compared with is the default call form's own: a better call form
      // of the row (callFormsOf) must not turn the default form's decline into a new decline here.
      if (!servedByLane(baseCell.defaultForm.verdict) && baseCell.defaultForm.cause == cell.cause) {
        ++inheritedDeclines;
        continue;
      }
      ++declines;
      out << "OPERAND_DTYPE_DECLINE " << entry.engine << ' ' << row->name << " base=" << baseKey.token << ' ' << position
          << ' ' << (cell.cause.empty() ? "UNSPECIFIED" : cell.cause) << ' ' << cell.reason << '\n';
    }
  };
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    if (row == nullptr || row->descriptorHash == 0) continue;
    sd::ops::DeclarableOp* op = sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash);
    if (op == nullptr || op->getOpDescriptor() == nullptr) continue;
    const int arity = kernelCoverageProbeArity(row);
    if (arity <= 0) continue;
    OperandDtypeSpace space;
    try {
      space = operandDtypeSpace(row, op->getOpDescriptor(), arity);
    } catch (const std::exception&) {
      continue;  // formatDtypeSweepGapReport names the row (DTYPE_SWEEP_GAP_ERROR)
    }
    const uint32_t swept = effectiveKernelSpecDtypes(row);
    bool rowHasCall = false;
    for (size_t i = 0; i < space.admitted.size(); ++i) {
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((space.admitted[i] & bit.first) == 0 || (space.bound[i] & bit.first) != 0) continue;
        const OperandTypeOverride operandType{static_cast<int>(i), kernelDTypeBitToDataType(bit.first)};
        try {
          // The first swept dtype cell under which native accepts the retyped call.
          SlotDescriptor sample;
          DataType base = DataType::UNKNOWN;
          std::string baseName;
          for (const auto& baseBit : kernelDTypeBitNames()) {
            if ((swept & baseBit.first) == 0) continue;
            const DataType candidate = kernelDTypeBitToDataType(baseBit.first);
            if (candidate == DataType::UNKNOWN) continue;
            // Only a base that is a census cell of the row (COVERAGE_BASE_NOT_A_CELL names the others), and its
            // retyped call is that cell's own call: the row with its output-type argument at the cell's value.
            const std::vector<CoverageKey> candidateKeys = coverageKeysOf(row, candidate, baseBit.second);
            if (candidateKeys.empty()) continue;
            const CoverageKey candidateKey = defaultCallKey(row, candidate, baseBit.second);
            KernelSpec callRow = *row;
            if (candidateKey.typeArgument >= 0)
              callRow.iArgDefaults[static_cast<size_t>(candidateKey.typeArgument)].defaultValue = candidateKey.targetValue;
            bool nativeAccepts = false;
            SlotDescriptor described =
                describeRowSampleWithOperandType(callRow, candidate, sampleDevice, operandType, nativeAccepts);
            if (!nativeAccepts) continue;
            sample = std::move(described);
            base = candidate;
            baseName = baseBit.second;
            break;
          }
          if (base == DataType::UNKNOWN) {
            ++nativeRejected;
            continue;
          }
          ++calls;
          rowHasCall = true;
          admitOnEveryLane(row, sample, defaultCallKey(row, base, baseName), "input" + std::to_string(i) + "=" + bit.second);
        } catch (const std::exception& e) {
          // One call that cannot be built or admitted does not hide every other call's line.
          ++errors;
          out << "OPERAND_DTYPE_CENSUS_ERROR " << row->name << " input" << i << '=' << bit.second << ' ' << e.what()
              << '\n';
        }
      }
    }
    // A row whose integer argument selects its output type (outputTypeArgumentOf) has its targets as
    // main census cells (coverageKeysOf), so no target is retyped here: a keyed row one cell per
    // (base, target) pair native accepts, a row whose dtype cell is output 0 (ggml_dequantize: every
    // input literal-pinned; nativeCoverageKeyedRow) one plain cell per base the argument names. Which
    // rows the derivation found, through which argument, and how many cells that gives -- for both
    // forms: it asks native instead of reading a row field, so the answer is stated to be read.
    if (memoizedOutputTypeArgument(row) >= 0) {
      const int typeArgument = memoizedOutputTypeArgument(row);
      const IArgParamSpec& argument = row->iArgDefaults[static_cast<size_t>(typeArgument)];
      out << "OPERAND_DTYPE_OUTPUT_ARGUMENT " << row->name << " iArg=" << argument.iArgIndex << ' '
          << (argument.name.empty() ? "-" : argument.name) << " keys=" << rowCoverageKeys(row).size() << '\n';
    } else if (nativeCoverageKeyedRow(row)) {
      // A free-dArg output row (memoizedOutputDArgKeyed): its D_ARG(0) selects output 0's type.
      out << "OPERAND_DTYPE_OUTPUT_DARG " << row->name << " dArg=0 keys=" << rowCoverageKeys(row).size() << '\n';
    }
    if (rowHasCall) ++rows;
  }
  out << "OPERAND_DTYPE_CENSUS_TOTAL rows=" << rows << " calls=" << calls << " nativeRejected=" << nativeRejected
      << " laneCells=" << laneCells << " admitted=" << admitted << " supplied=" << supplied << " declines=" << declines
      << " inheritedDeclines=" << inheritedDeclines << " errors=" << errors << '\n';
  const std::string report = out.str();
  std::lock_guard<std::mutex> lock(reportMutex);
  if (reports.emplace(fingerprint, report).second) {
    computedOrder.push_back(fingerprint);
    while (computedOrder.size() > kRetainedCoverageFingerprints) {
      reports.erase(computedOrder.front());
      computedOrder.pop_front();
    }
  }
  return report;
}

std::vector<LongType> kernelCoverageAxisTadDims(const KernelSpec* row, const ProbeExtents& extents) {
  if (row == nullptr || !row->iArgDefaults.empty() ||
      std::find(row->alignments.begin(), row->alignments.end(), KernelOperandAlignment::AXIS_TAD) ==
          row->alignments.end())
    return {};
  // The probe index space is [uniformRows, uniformCols]. A broadcast extent
  // holds ProbeExtents::broadcastAxis at 1, so the TAD runs along the other.
  if (extents.broadcastAxis == 0) return {1};
  if (extents.broadcastAxis == 1) return {0};
  return {0, 1};
}

int kernelCoverageProbeIndexSpaceRank(const KernelSpec* row) {
  if (row == nullptr) return 1;
  for (const auto& rule : row->alignments) {
    if (rule == KernelOperandAlignment::SHARED_AXES) return 2;
  }
  return 1;
}

SampleOperandSource kernelCoverageSampleOperandSource(const KernelSpec* row, int operand) {
  if (row == nullptr || operand < 0) return SampleOperandSource::RUNTIME;
  bool declared = row->sourceCoordKind == SourceCoordKind::INDIRECT && row->indexMovement.dataOperand < 0 &&
                  row->indexMovement.shapeOperand == operand;
  for (const auto& lit : row->literalIntInputs) declared = declared || lit.operandIndex == operand;
  if (!declared) return SampleOperandSource::RUNTIME;
  NativeSlot slot;
  buildKernelCoverageProbeSlot(row, slot);
  if (slot.ident.op == nullptr || operand >= slot.wiring.numInputs) return SampleOperandSource::CONSTANT;
  const auto* descriptor = slot.ident.op->getOpDescriptor();
  const bool readsValues =
      descriptor->declaresShapeValueInputs() &&
      descriptor->usesInputValuesForShape(operand, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs,
                                          slot.args.numBArgs);
  return readsValues ? SampleOperandSource::SHAPE_CONTROL : SampleOperandSource::CONSTANT;
}

std::vector<std::vector<LongType>> kernelCoverageProbeInputShapes(const KernelSpec* row, int numInputs) {
  return kernelCoverageProbeInputShapes(row, numInputs, ProbeExtents{});
}

std::vector<std::vector<LongType>> kernelCoverageProbeInputShapes(const KernelSpec* row, int numInputs,
                                                                   const ProbeExtents& extents) {
  const int n = numInputs > 0 ? numInputs : kernelCoverageProbeArity(row);
  const int rank = kernelCoverageProbeIndexSpaceRank(row);
  std::vector<std::vector<LongType>> shapes(static_cast<size_t>(n > 0 ? n : 1),
                                            std::vector<LongType>(static_cast<size_t>(rank), 1));
  if (row == nullptr || n <= 0) return shapes;
  // A row that declares its operand shapes (sampleInputShapes) is built at
  // exactly those; a literal operand takes its own declared shape, else the
  // row's sample shape for that operand (rank 0 for a scalar literal), else
  // a flat vector of its values.
  if (!row->sampleInputShapes.empty()) {
    for (size_t i = 0; i < shapes.size() && i < row->sampleInputShapes.size(); ++i)
      shapes[i].assign(row->sampleInputShapes[i].begin(), row->sampleInputShapes[i].end());
    for (const auto& lit : row->literalIntInputs) {
      if (lit.operandIndex < 0 || lit.operandIndex >= n) continue;
      const auto operand = static_cast<size_t>(lit.operandIndex);
      if (!lit.shape.empty())
        shapes[operand].assign(lit.shape.begin(), lit.shape.end());
      else if (operand >= row->sampleInputShapes.size())
        shapes[operand] = {static_cast<LongType>(lit.values.size())};
    }
    return shapes;
  }
  if (row->sourceCoordKind != SourceCoordKind::INDIRECT) {
    // Every row is probed at the sample the parity harness builds it at
    // (KernelSpecLaneRowParityTest#shapeFor: [4, 64]; MATMUL (8,16) x
    // (16,6); a NORMALIZATION parameter (1, 64)). Admission is
    // shape-dependent -- a fold's association order, a float carrier's 2^24
    // bound, a bounded output -- and an extent-1 index space answers all of
    // them trivially (a one-element fold has no order), so the registry
    // would promise an emission the tested shape supplies or declines. A
    // row's declared construction arguments (strided_slice's end0/end1,
    // slice's size0/size1, split's num_splits, pad's (2,2) paddings,
    // tensormmul's contracted axes) are written against this sample too. A
    // literal operand takes its own declared shape. An aligned operand takes
    // the shape its alignment states against that [4, 64] index space: a
    // CHANNEL operand is the rank-1 channel vector, a SHARED_AXES operand is
    // the index space less its leading axis (prelu's alpha), and a
    // REDUCED_AXES operand is the one-element gradient that broadcasts as is.
    for (size_t i = 0; i < shapes.size(); ++i) {
      const KernelOperandAlignment alignment =
          i < row->alignments.size() ? row->alignments[i] : KernelOperandAlignment::SAME_SHAPE;
      if (!extents.wholeOneValueOperands &&
          (alignment == KernelOperandAlignment::FIRST_ELEMENT ||
           std::find(row->scalarBoundInputs.begin(), row->scalarBoundInputs.end(), static_cast<int>(i)) !=
               row->scalarBoundInputs.end())) {
        // Honor one-value and scalar-bound metadata in the default geometry:
        // the rank-0 scalar a caller passes. ProbeExtents::wholeOneValueOperands
        // presents the operand whole instead (the shape below), the other call
        // a value read at its element 0 admits (cachedEngineLaneCoverage
        // probes both). Explicit sample shapes and literal controls keep their own
        // authority.
        shapes[i].clear();
        continue;
      }
      if (row->category == KernelCategory::MATMUL)
        shapes[i] = i == 0 ? std::vector<LongType>{extents.matmulM, extents.matmulK}
                   : i == 1 ? std::vector<LongType>{extents.matmulK, extents.matmulN}
                            : std::vector<LongType>{1, extents.matmulN};
      else if (row->category == KernelCategory::NORMALIZATION && i > 0)
        shapes[i] = {1, extents.normParamCols};
      else if (alignment == KernelOperandAlignment::CHANNEL || (alignment == KernelOperandAlignment::SHARED_AXES && i > 0))
        shapes[i] = {extents.channelExtent};
      else if (alignment == KernelOperandAlignment::REDUCED_AXES)
        shapes[i] = {1, 1};
      else if (alignment == KernelOperandAlignment::AXIS_TAD && i > 0 &&
               kernelCoverageAxisTadDims(row, extents).size() == 1)
        // One value per element of the single-axis TAD, the rank-1 vector a
        // legacy broadcast caller passes; over every axis it is the index
        // space's own shape (below).
        shapes[i] = {kernelCoverageAxisTadDims(row, extents)[0] == 0 ? extents.uniformRows : extents.uniformCols};
      else {
        shapes[i] = {extents.uniformRows, extents.uniformCols};
        // The forwarded input of a two-input IDENTITY body (assign(x, y)'s y)
        // broadcasts into the output exactly as a binary row's second operand.
        const bool broadcastsIntoOutput =
            row->category == KernelCategory::BINARY_ELEMENTWISE ||
            (row->category == KernelCategory::IDENTITY && row->hasBody && metaForwardedInput(row) == static_cast<int>(i));
        // The explicit index-space operand (KernelSpec::indexSpaceInput: a binary _bp row's eps, the forward
        // broadcast domain gradO) is the domain the other operands broadcast into, never a broadcast operand itself:
        // native requires it at broadcast(x, y) (mod.cpp / floormod.cpp's shape functions), so a broadcast or
        // one-element eps is a call no caller makes.
        const bool indexSpaceOperand = row->indexSpaceInput == static_cast<int>(i);
        if (i > 0 && broadcastsIntoOutput && !indexSpaceOperand) {
          // ProbeExtents::oneElementOperand: the scalar second operand; else
          // ProbeExtents::broadcastAxis: the broadcast binary building block.
          if (extents.oneElementOperand)
            shapes[i].clear();
          else if (extents.broadcastAxis >= 0 && extents.broadcastAxis < 2)
            shapes[i][static_cast<size_t>(extents.broadcastAxis)] = 1;
        }
      }
    }
    for (const auto& lit : row->literalIntInputs) {
      if (lit.operandIndex < 0 || lit.operandIndex >= n) continue;
      shapes[static_cast<size_t>(lit.operandIndex)] =
          lit.shape.empty() ? std::vector<LongType>{static_cast<LongType>(lit.values.size())}
                            : std::vector<LongType>(lit.shape.begin(), lit.shape.end());
    }
    return shapes;
  }
  const IndexMovement& idx = row->indexMovement;
  // Two distinct, in-range index rows -- never a single degenerate [0] that
  // a length-1 axis would make the ONLY legal index anyway -- and a
  // matching extent for every non-indexed "payload" axis (arbitrary, just
  // non-degenerate; chosen equal to kRows so every synthesized operand in
  // this row shares one uniform extent).
  const LongType kRows = 2;
  const int depth = idx.indexDepth > 0 ? idx.indexDepth : 1;
  auto setShape = [&](int position, std::vector<LongType> shape) {
    if (position >= 0 && static_cast<size_t>(position) < shapes.size()) shapes[static_cast<size_t>(position)] = std::move(shape);
  };
  if (idx.stackedDataInputs) {
    // [table..., ids]: every data operand is its own 2-row table along its
    // leading axis; ids select rows 0/1 of whichever table is wired.
    for (int i = 0; i < n - 1; ++i) setShape(i, {kRows, kRows});
    setShape(n - 1, {kRows});
    return shapes;
  }
  if (idx.indexDepth > 0) {
    // gather_nd/scatter_nd family: one index row addresses `depth` leading
    // axes together, so the data/output side needs `depth` axes of extent
    // kRows for a zero-filled index tuple to stay non-degenerate, plus one
    // trailing payload axis the index tuple does not itself address.
    std::vector<LongType> dataShape(static_cast<size_t>(depth), kRows);
    dataShape.push_back(kRows);
    if (idx.dataOperand >= 0) setShape(idx.dataOperand, dataShape);
    setShape(idx.indexOperand, {kRows, static_cast<LongType>(depth)});
    if (idx.updatesOperand >= 0) setShape(idx.updatesOperand, {kRows, kRows});
    if (idx.shapeOperand >= 0) setShape(idx.shapeOperand, {static_cast<LongType>(depth) + 1});
  } else {
    // Single-axis family (gather/embedding_lookup/legacy_pull_rows/
    // scatter_add et al.): the addressed `axis` gets extent kRows on the
    // data/updates side; every other axis stays the same minimal extent so
    // the operand has a genuine rank >= 2 shape (a bare rank-1 extent-kRows
    // operand alone degenerates several shape functions' "a free axis
    // besides the addressed one" assumption).
    const int axis = idx.axis >= 0 ? idx.axis : 0;
    const int dataRank = axis + 2;
    std::vector<LongType> dataShape(static_cast<size_t>(dataRank), kRows);
    if (idx.dataOperand >= 0) setShape(idx.dataOperand, dataShape);
    setShape(idx.indexOperand, {kRows});
    if (idx.updatesOperand >= 0) setShape(idx.updatesOperand, dataShape);
    // A SCATTER row with no base operand (gather_bp) sizes its output from its shape operand's VALUES, each kRows
    // (fillDeclaredSampleOperands): a dataRank-length vector names dataShape, the output the dataShape updates
    // scatter into along `axis` (updates = output with the axis extent replaced by the kRows indices), as the
    // indexDepth branch's depth + 1 does above. Left at the default {1}, the call scattered [kRows, kRows] updates
    // into a [kRows] output, which is no gather's adjoint.
    if (idx.shapeOperand >= 0) setShape(idx.shapeOperand, {static_cast<LongType>(dataRank)});
  }
  return shapes;
}

const char* kernelBuildVerdictName(KernelBuildVerdict v) {
  switch (v) {
    case KernelBuildVerdict::GENERIC:
      return "GENERIC";
    case KernelBuildVerdict::NEEDS_BUILDER:
      return "NEEDS_BUILDER";
  }
  return "NEEDS_BUILDER";
}

std::vector<KernelBuildRow> classifyKernelBuildCoverage() {
  std::vector<KernelBuildRow> out;
  registerBuiltinKernelSpecs();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {

    KernelBuildRow build;
    build.rowName = row->name;
    build.identityKind = kernelIdentityKindName(row->identity);
    build.category = kernelCategoryName(row->category);
    build.numInputs = row->numInputs;
    // Only tArg-read scalars are construction arguments; classifyKernelBuildScalars
    // emits exactly these, in the order this count walks.
    build.scalarCount = 0;
    for (const ScalarParamSpec& s : row->scalars)
      if (scalarReadsTArg(s)) ++build.scalarCount;
    // Appended last: see KernelBuildRow's own doc in
    // KernelLaneCoverage.h for why these two counts exist alongside
    // scalarCount.
    build.iArgCount = static_cast<int>(row->iArgDefaults.size());
    build.literalIntCount = static_cast<int>(row->literalIntInputs.size());

    // Same op-name resolution every lane's own typed probe already uses: a
    // CANONICAL row's descriptorHash is the one real registered-op identity;
    // a LEGACY/NATIVE_FUSED row has none (descriptorHash stays 0 for an
    // explicit legacy/native-fused spec per KernelSpec.h), so op stays null
    // and opName falls back to the row's own authoring name.
    sd::ops::DeclarableOp* op = row->descriptorHash != 0
                                     ? sd::ops::OpRegistrator::getInstance().getOperation(row->descriptorHash)
                                     : nullptr;
    build.opName = (op != nullptr && op->getOpName() != nullptr) ? *op->getOpName() : row->name;

    if (row->identity == KernelIdentityKind::CANONICAL && op != nullptr) {
      // Identity resolution is necessary but was wrongly treated
      // as sufficient by the previous round (every CANONICAL-resolved row
      // got GENERIC unconditionally). GENERIC now also requires every one
      // of the op's own OpDescriptor-declared TArg/IArg/input floors to be
      // met by what this row actually supplies -- checked against real
      // metadata, never a per-op name list. A 0/-1/-2 declared count is the
      // framework's own "no fixed floor, op self-validates or needs only
      // non-empty" convention (DeclarableOp::validateArguments /
      // validateNonEmptyInput) and is deliberately never treated as a
      // provable shortfall here.
      auto* desc = op->getOpDescriptor();
      std::string shortfall;

      // The supplied counts are exactly what buildKernelCoverageProbeSlot puts
      // on the row's sample slot, never a proxy: TArgs are the row's
      // sampleTArgs when it declares them, else one past the highest
      // tArg-reading scalar's tArgIndex (its non-tArg scalars supply none);
      // IArgs are one past the highest iArgDefault index.
      int suppliedTArgs = static_cast<int>(row->sampleTArgs.size());
      if (suppliedTArgs == 0)
        for (const ScalarParamSpec& s : row->scalars)
          if (scalarReadsTArg(s)) suppliedTArgs = std::max(suppliedTArgs, s.tArgIndex + 1);
      int suppliedIArgs = 0;
      for (const IArgParamSpec& a : row->iArgDefaults) suppliedIArgs = std::max(suppliedIArgs, a.iArgIndex + 1);

      const int declaredTArgs = desc != nullptr ? desc->getNumberOfTArgs() : 0;
      if (declaredTArgs > 0 && suppliedTArgs < declaredTArgs) {
        shortfall = "declares " + std::to_string(declaredTArgs) + " TArg(s), row's sample supplies " +
                    std::to_string(suppliedTArgs);
      }

      const int declaredIArgs = desc != nullptr ? desc->getNumberOfIArgs() : 0;
      if (shortfall.empty() && declaredIArgs > 0 && suppliedIArgs < declaredIArgs) {
        shortfall = "declares " + std::to_string(declaredIArgs) + " IArg(s), row's sample supplies " +
                    std::to_string(suppliedIArgs);
      }

      if (shortfall.empty()) {
        // Input floor: the op's own declared positive count, OR one past
        // the highest operand ordinal this row's own structural metadata
        // names (literalIntInputs; IndexMovement for a DATA_MOVEMENT row
        // with sourceCoordKind == INDIRECT) -- whichever is higher. Either
        // source can be the binding one: gather's declared numInputs is
        // already 2 (no literalIntInputs needed), while pad's declared
        // numInputs is -2 (no fixed floor) but its own literalIntInputs
        // entry at operandIndex=1 proves a real 2-input floor.
        const int declaredInputs = desc != nullptr ? desc->getNumberOfInputs() : 0;
        int inputFloor = declaredInputs > 0 ? declaredInputs : 0;

        for (const LiteralIntInputSpec& lit : row->literalIntInputs) {
          inputFloor = std::max(inputFloor, lit.operandIndex + 1);
        }

        if (row->category == KernelCategory::DATA_MOVEMENT &&
            row->sourceCoordKind == SourceCoordKind::INDIRECT) {
          const IndexMovement& im = row->indexMovement;
          inputFloor = std::max(inputFloor, im.indexOperand + 1);
          inputFloor = std::max(inputFloor, im.dataOperand + 1);
          inputFloor = std::max(inputFloor, im.shapeOperand + 1);
          inputFloor = std::max(inputFloor, im.updatesOperand + 1);
        }

        if (inputFloor > 0 && row->numInputs < inputFloor) {
          shortfall = "declares/structurally needs " + std::to_string(inputFloor) +
                      " input(s), row only supplies numInputs=" + std::to_string(row->numInputs);
        }
      }

      if (shortfall.empty()) {
        // KernelSpecRegistry::add() already validated this exact name
        // resolves through OpRegistrator::getOperation at registration
        // time (its CANONICAL-name check rejects an add() whose name does
        // not) -- reused here rather than re-deriving a second identity
        // proof; the floor checks above are the additional construction
        // proof this round adds on top of it.
        build.verdict = KernelBuildVerdict::GENERIC;
      } else {
        build.verdict = KernelBuildVerdict::NEEDS_BUILDER;
        build.reason = "CANONICAL identity resolves to op '" + build.opName +
                        "' but the row is underspecified for a generic construction: " + shortfall;
      }
    } else if (row->identity == KernelIdentityKind::LEGACY) {
      build.verdict = KernelBuildVerdict::NEEDS_BUILDER;
      build.reason = "LEGACY identity (family=" + std::to_string(row->legacyFamily) +
                      ",opNum=" + std::to_string(row->legacyOpNum) +
                      "): row name/alias is diagnostic only, never validated constructible by "
                      "OpRegistrator::getOperation -- needs a legacy (family,opNum)->op builder";
    } else if (row->identity == KernelIdentityKind::NATIVE_FUSED) {
      build.verdict = KernelBuildVerdict::NEEDS_BUILDER;
      // Generalized at the source (construction-gaps task, Cause 2): export the REAL
      // constructible host op, the member code iArg, and the required input count from THIS
      // row's own registered FusedBindingProfile (KernelSpecRegistry::fusedBindings(), populated
      // by bindFusedMember()/bindFusedMembers() in KernelSpecFusedMembers.cpp) -- never a
      // hand-written per-row table. `profile.code` is the exact FusedElemOp enumerator value
      // (fusedElementwiseChain.h) this row was bound under; `profile.target` is the KernelSpec
      // row name a profile is keyed to (normalized to the primary name when bound), so matching
      // it against `row->name` finds this row's own profile, not a guess; `profile.inputs.size()`
      // is the exact operand count the chain wires for this member (1 for a unary member using
      // only kFusedChain, 2 for a binary member also using kFusedSecondary) -- the generic
      // numInputs floor a Java-side builder needs, never llm.h's doc text re-derived by hand.
      // KernelCatalogConstruction (platform-tests, Java) parses host/code/numInputs out of this
      // reason string generically for ANY NATIVE_FUSED row, not just today's one row.
      // fusedBindings() returns by value: bind it to a named local first so a pointer into it
      // stays valid past the end of the lookup loop (a pointer into the range-for's own hidden
      // temporary would dangle the instant the loop ends).
      const std::vector<FusedBindingProfile> fusedProfiles = KernelSpecRegistry::getInstance().fusedBindings();
      const FusedBindingProfile* fusedProfile = nullptr;
      for (const auto& candidate : fusedProfiles) {
        if (candidate.target == row->name) {
          fusedProfile = &candidate;
          break;
        }
      }
      if (fusedProfile != nullptr) {
        build.reason = "NATIVE_FUSED identity (authority=" + row->sourceAuthority +
                        "): host=fused_elementwise_chain member=" + fusedProfile->member +
                        " code=" + std::to_string(fusedProfile->code) +
                        " numInputs=" + std::to_string(fusedProfile->inputs.size()) +
                        " -- not a standalone constructible op by its own row name, but "
                        "constructible via the named host op with the named iArg; needs a "
                        "fused-chain-code builder that reads these fields generically";
      } else {
        // No bindFusedMember() call named this exact row yet -- the one case this task's own
        // native census honestly cannot resolve generically (there is nothing to parse a
        // host/code/numInputs triple out of), so the message stays the original, unparseable
        // shape rather than fabricating fields that do not exist.
        build.reason = "NATIVE_FUSED identity (authority=" + row->sourceAuthority +
                        "): fused_elementwise_chain member code, not a standalone constructible "
                        "op, and no FusedBindingProfile names this row yet -- needs a "
                        "fused-chain-code builder";
      }
    } else {
      build.verdict = KernelBuildVerdict::NEEDS_BUILDER;
      build.reason = "CANONICAL identity but descriptorHash=" + std::to_string(row->descriptorHash) +
                      " resolved to no registered op -- needs investigation, not a generic builder";
    }
    out.push_back(std::move(build));
  }
  return out;
}

std::vector<KernelBuildScalarRow> classifyKernelBuildScalars() {
  std::vector<KernelBuildScalarRow> out;
  registerBuiltinKernelSpecs();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    for (size_t i = 0; i < row->scalars.size(); ++i) {
      const ScalarParamSpec& s = row->scalars[i];
      // A length ratio or tArg-group presence is no tArg a builder supplies.
      if (!scalarReadsTArg(s)) continue;
      out.push_back(KernelBuildScalarRow{row->name, static_cast<int>(i), s.name, s.tArgIndex, s.defaultValue,
                                          s.required, s.exactCompare});
    }
  }
  return out;
}

std::vector<KernelBuildIArgRow> classifyKernelBuildIArgs() {
  std::vector<KernelBuildIArgRow> out;
  registerBuiltinKernelSpecs();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    for (size_t i = 0; i < row->iArgDefaults.size(); ++i) {
      const IArgParamSpec& a = row->iArgDefaults[i];
      out.push_back(KernelBuildIArgRow{row->name, static_cast<int>(i), a.name, a.iArgIndex, a.defaultValue});
    }
  }
  return out;
}

std::vector<KernelBuildLiteralIntRow> classifyKernelBuildLiteralInts() {
  std::vector<KernelBuildLiteralIntRow> out;
  registerBuiltinKernelSpecs();
  for (const KernelSpec* row : KernelSpecRegistry::getInstance().all()) {
    for (size_t i = 0; i < row->literalIntInputs.size(); ++i) {
      const LiteralIntInputSpec& lit = row->literalIntInputs[i];
      // The short-code vocabulary nativeCoverageDtypes() names a cell with:
      // the KDT_* codes kernelDTypeBitNames() already maps to/from
      // sd::DataType for the COVERAGE/COVERAGE_EXPECTED dtype field, widened
      // by the native-only storage types (F8 and F8_E5M2 among them) a native
      // descriptor admits -- reused here instead of a second dtype-name table,
      // and the vocabulary KernelSpecLaneRowParityTest.java's and
      // KernelCatalogConstruction.java's dtypeFromCode() parse. A type outside
      // it has no code, and exporting another type's code in its place would
      // pin the wrong operand dtype for the harness's dtype sweep.
      const std::string dtypeCode = nativeCoverageDtypeName(lit.dtype);
      if (dtypeCode == kNoCoverageDtypeToken) {
        const std::string message = "coverage build literal-int: row '" + std::string(row->name) + "' operand " +
                                    std::to_string(lit.operandIndex) + " pins dtype " +
                                    DataTypeUtils::asString(lit.dtype) + ", which has no coverage dtype code";
        THROW_EXCEPTION(message.c_str());
      }
      // The operand's resolved shape, as kernelCoverageProbeInputShapes builds
      // it: its own, else the row's sample shape for it (empty: rank 0), else
      // a flat vector of its values.
      std::vector<int64_t> shape = lit.shape;
      if (shape.empty()) {
        const bool sampled = lit.operandIndex >= 0 &&
                             static_cast<size_t>(lit.operandIndex) < row->sampleInputShapes.size();
        shape = sampled ? row->sampleInputShapes[static_cast<size_t>(lit.operandIndex)]
                        : std::vector<int64_t>{static_cast<int64_t>(lit.values.size())};
      }
      out.push_back(
          KernelBuildLiteralIntRow{row->name, static_cast<int>(i), lit.operandIndex, dtypeCode, lit.values, shape});
    }
  }
  return out;
}

std::string formatKernelBuildCoverageReport() {
  std::ostringstream out;
  std::vector<KernelBuildScalarRow> scalars = classifyKernelBuildScalars();
  std::vector<KernelBuildIArgRow> iArgs = classifyKernelBuildIArgs();
  std::vector<KernelBuildLiteralIntRow> literalInts = classifyKernelBuildLiteralInts();
  size_t scalarIdx = 0;
  size_t iArgIdx = 0;
  size_t literalIntIdx = 0;
  for (const KernelBuildRow& row : classifyKernelBuildCoverage()) {
    // The row's own dtype cell (kernelCoverageDtypeCell, NativeTypePolicy.h),
    // looked up by name since KernelBuildRow carries no KernelSpec pointer:
    // KernelCatalogConstruction.java's operandFor reads this field instead of
    // hard-coding which operand the harness's dtype sweep binds to.
    const KernelDtypeCell cell = kernelCoverageDtypeCell(KernelSpecRegistry::getInstance().find(row.rowName));
    out << "COVERAGE_BUILD " << row.rowName << " " << row.opName << " " << row.identityKind << " " << row.category
        << " " << row.numInputs << " " << row.scalarCount << " " << kernelBuildVerdictName(row.verdict)
        << " cell=" << (cell.isOutput ? "out" : "in") << ":" << cell.index;
    if (row.verdict == KernelBuildVerdict::NEEDS_BUILDER) out << " " << row.reason;
    out << "\n";
    // classifyKernelBuildScalars()/classifyKernelBuildIArgs()/
    // classifyKernelBuildLiteralInts() each walk the identical complete
    // registry order classifyKernelBuildCoverage() just walked, so three
    // running cursors line each row up with exactly its own
    // scalarCount/iArgCount/literalIntCount entries without a second
    // name-keyed lookup.
    for (int i = 0; i < row.scalarCount; ++i) {
      const KernelBuildScalarRow& s = scalars[scalarIdx++];
      out << "COVERAGE_BUILD_SCALAR " << s.rowName << " " << s.index << " " << s.name << " " << s.tArgIndex << " "
          << s.defaultValue << " " << (s.required ? "true" : "false") << " " << (s.exactCompare ? "true" : "false")
          << "\n";
    }
    for (int i = 0; i < row.iArgCount; ++i) {
      const KernelBuildIArgRow& a = iArgs[iArgIdx++];
      out << "COVERAGE_BUILD_IARG " << a.rowName << " " << a.index << " " << a.name << " " << a.iArgIndex << " "
          << a.defaultValue << "\n";
    }
    for (int i = 0; i < row.literalIntCount; ++i) {
      const KernelBuildLiteralIntRow& lit = literalInts[literalIntIdx++];
      out << "COVERAGE_BUILD_LITERAL_INT " << lit.rowName << " " << lit.index << " " << lit.operandIndex << " "
          << lit.dtypeCode << " " << lit.shape.size();
      for (int64_t s : lit.shape) out << " " << s;
      out << " " << lit.values.size();
      for (int64_t v : lit.values) out << " " << v;
      out << "\n";
    }
    // Structural metadata a generic Java/C++ construction recipe needs but the
    // sections above never carried: which operand is the index/data/updates/
    // shape slot of a gather/scatter row (IndexMovement, KernelSpec.h), which
    // operand position maps to which broadcast/channel/reduction-gradient
    // convention (alignments, KernelSpec.h -- a row with an index-space input
    // places every operand by this list), and which MATMUL operand is the
    // declared bias vs. a second GEMM operand (MatmulArgSpec.biasInput/
    // leftRowDims). Without these, a harness can only guess a uniform
    // same-dtype/same-shape operand for every position -- correct for a plain
    // elementwise row, wrong for an index operand (must be an integer type,
    // in range), a CHANNEL/REDUCED_AXES-aligned operand (wrong rank/length
    // throws a native REQUIRE_TRUE), or a MATMUL operand beyond the first two
    // (a bias row's [1,N] convention does not hold for a second weight
    // operand like fused_gemm_swiglu's wUp). Looked up by name here (not
    // carried on KernelBuildRow) because this is 0-or-1 structural data per
    // row, not a variable-length list the scalar/iArg/literalInt cursors
    // above need to stay aligned against.
    const KernelSpec* spec = KernelSpecRegistry::getInstance().find(row.rowName);
    if (spec != nullptr && spec->sourceCoordKind == SourceCoordKind::INDIRECT) {
      const IndexMovement& im = spec->indexMovement;
      out << "COVERAGE_BUILD_INDEXMOVEMENT " << row.rowName << " " << indexDirectionName(im.direction) << " "
          << indexMonoidName(im.monoid) << " " << im.indexOperand << " " << im.dataOperand << " " << im.shapeOperand
          << " " << im.updatesOperand << " " << im.axis << " " << im.indexDepth << "\n";
    }
    if (spec != nullptr) {
      for (size_t i = 0; i < spec->alignments.size(); ++i) {
        out << "COVERAGE_BUILD_ALIGNMENT " << row.rowName << " " << i << " "
            << kernelOperandAlignmentName(spec->alignments[i]) << "\n";
      }
    }
    // A scalar-bound input (clipbyvalue's bounds, axpy's alpha) is an operand a
    // call may leave out: bound k is then read from tArg k, else from the row's
    // default where it has one (kernelExprTArgInputCount / scalarBoundValue,
    // KernelExprEmitter.cpp). It is no ScalarParamSpec, so no
    // COVERAGE_BUILD_SCALAR line states it, and a harness that builds the
    // tArg or default form had nothing to read the binding from.
    //   COVERAGE_BUILD_SCALAR_BOUND <row> <k> <inputIndex> <default|none>
    if (spec != nullptr) {
      for (size_t k = 0; k < spec->scalarBoundInputs.size(); ++k) {
        out << "COVERAGE_BUILD_SCALAR_BOUND " << row.rowName << " " << k << " " << spec->scalarBoundInputs[k] << " ";
        if (k < spec->scalarBoundInputDefaults.size() && !std::isnan(spec->scalarBoundInputDefaults[k])) {
          std::ostringstream value;
          value.precision(17);
          value << spec->scalarBoundInputDefaults[k];
          out << value.str();
        } else {
          out << "none";
        }
        out << "\n";
      }
    }
    if (spec != nullptr && spec->category == KernelCategory::MATMUL) {
      // The last field is the row's matmulBackwardPair: (x, y, eps) whose
      // outputs are the two gradient GEMMs, not one product of x and y.
      out << "COVERAGE_BUILD_MATMUL " << row.rowName << " " << spec->matmulArgs.biasInput << " "
          << spec->matmulArgs.leftRowDims << " " << (spec->matmulBackwardPair ? 1 : 0) << "\n";
    }
    // The row's LINALG op (KernelSpec::linalgOp, LinalgOpKind.h), so a harness holds a LINEAR_SOLVE row's floating
    // result to that op's own error bound (the LUP inverse's normwise forward-error bound for INVERSE). A LINEAR_SOLVE
    // row stating no LINALG op is the TRIANGULAR_SOLVE describer's (RowDispatchSelect.cpp's category switch,
    // describeTriangularSolveContract): it is named triangular_solve, never given a linalgOp, which would select the
    // LINALG region instead.
    //   COVERAGE_BUILD_LINALG <row> <linalgOpKindName>|triangular_solve
    if (spec != nullptr && spec->linalgOp != LinalgOpKind::NONE)
      out << "COVERAGE_BUILD_LINALG " << row.rowName << " " << linalgOpKindName(spec->linalgOp) << "\n";
    else if (spec != nullptr && spec->category == KernelCategory::LINEAR_SOLVE && spec->name == "triangular_solve")
      out << "COVERAGE_BUILD_LINALG " << row.rowName << " triangular_solve\n";
    else if (spec != nullptr && spec->category == KernelCategory::LINEAR_SOLVE &&
             (spec->name == "lstsq" || spec->name == "solve_ls"))
      out << "COVERAGE_BUILD_LINALG " << row.rowName << " lstsq\n";
    if (spec != nullptr) {
      // The row's sample construction arguments, exactly as the native probe
      // (kernelCoverageProbe*) applies them, so a harness builds the same
      // sample: sampleTArgs whenever the row declares them, in place of its
      // scalars' defaults.
      //   COVERAGE_BUILD_SAMPLE_TARGS <row> <count> <values...>
      //   COVERAGE_BUILD_PROBE_TARGS <row> <count> <values...>
      //   COVERAGE_BUILD_SAMPLE_BARGS <row> <count> <0|1...>
      //   COVERAGE_BUILD_SAMPLE_SHAPE <row> <operandIndex> <rank> <dims...>
      //   COVERAGE_BUILD_SAMPLE_STRING <row> <index> <rest of line>
      //   COVERAGE_BUILD_SAMPLE_CONSTANT <row> <operandIndex>
      //   COVERAGE_BUILD_SAMPLE_DTYPE <row> <sweptDtype> <operandIndex> <dtype>
      // (a declared value operand the live plan holds as a graph constant,
      // kernelCoverageSampleOperandSource). None starts with "COVERAGE " (see
      // KernelLaneCoverage.h), so the existing parsers are unaffected.
      NativeSlot sampleSlot;
      buildKernelCoverageProbeSlot(spec, sampleSlot);
      for (int i = 0; i < sampleSlot.wiring.numInputs; ++i)
        if (kernelCoverageSampleOperandSource(spec, i) == SampleOperandSource::CONSTANT)
          out << "COVERAGE_BUILD_SAMPLE_CONSTANT " << row.rowName << " " << i << "\n";
      if (!spec->sampleTArgs.empty()) {
        std::ostringstream values;
        values.precision(17);
        for (double v : spec->sampleTArgs) values << " " << v;
        out << "COVERAGE_BUILD_SAMPLE_TARGS " << row.rowName << " " << spec->sampleTArgs.size() << values.str()
            << "\n";
      }
      // The row's declared integer-overflow contract (KernelSpec::integerOverflow), for a harness that rounds a
      // wider re-run down to an integral output; an undeclared row emits nothing.
      //   COVERAGE_BUILD_INT_OVERFLOW <row> SATURATE|WRAP|MODULAR
      if (spec->integerOverflow != IntegerOverflow::UNDECLARED)
        out << "COVERAGE_BUILD_INT_OVERFLOW " << row.rowName << " " << integerOverflowName(spec->integerOverflow)
            << "\n";
      // The row's declared ladder divergences (KernelSpec::ladderDivergences), <dtypes> in kernelDTypeBitNames()'s
      // short vocabulary, comma-separated:
      //   COVERAGE_BUILD_LADDER_DIVERGENCE <row> <input> <pole> <dtypes> <ruling>
      for (const auto& divergence : spec->ladderDivergences) {
        std::string types;
        for (const auto& bit : kernelDTypeBitNames()) {
          if ((divergence.dtypes & bit.first) == 0) continue;
          if (!types.empty()) types += ",";
          types += bit.second;
        }
        std::ostringstream pole;
        pole.precision(17);
        pole << divergence.pole;
        out << "COVERAGE_BUILD_LADDER_DIVERGENCE " << row.rowName << " " << divergence.input << " " << pole.str()
            << " " << types << " " << divergence.ruling << "\n";
      }
      // The probe slot's whole tArg list, as buildKernelCoverageProbeSlot places it: each tArg-read scalar's
      // default at its own tArgIndex (an index no scalar declares, between them, holds 0.0), else the row's
      // sampleTArgs. It is the call every lane's verdict for the row is computed on, so a harness builds its call's
      // tArgs from this list and never from the scalars' declared order (CompareAndSet declares compare, eps and
      // mode at tArgs 0, 2 and 3: four tArgs, not three).
      if (sampleSlot.args.numTArgs > 0 && sampleSlot.args.tArgs != nullptr) {
        std::ostringstream values;
        values.precision(17);
        for (int t = 0; t < sampleSlot.args.numTArgs; ++t) values << " " << sampleSlot.args.tArgs[t];
        out << "COVERAGE_BUILD_PROBE_TARGS " << row.rowName << " " << sampleSlot.args.numTArgs << values.str() << "\n";
      }
      if (!spec->sampleBArgs.empty()) {
        out << "COVERAGE_BUILD_SAMPLE_BARGS " << row.rowName << " " << spec->sampleBArgs.size();
        for (bool b : spec->sampleBArgs) out << " " << (b ? 1 : 0);
        out << "\n";
      }
      // The declared equal parts of the sample's operands (KernelSpec::sampleOperandRelations), which
      // buildNativeSampleCall applies after every other fill, so a harness applies the same ones:
      //   COVERAGE_BUILD_SAMPLE_RELATION <row> <operand> <of> <period> <phase> <offset> <wholeSlices 0|1>
      for (const SampleOperandRelation& relation : spec->sampleOperandRelations) {
        std::ostringstream offset;
        offset.precision(17);
        offset << relation.offset;
        out << "COVERAGE_BUILD_SAMPLE_RELATION " << row.rowName << " " << relation.operand << " " << relation.of
            << " " << relation.period << " " << relation.phase << " " << offset.str() << " "
            << (relation.wholeSlices ? 1 : 0) << "\n";
      }
      // The shapes the coverage probe admitted the row at, so the parity
      // harness builds exactly the geometry the verdict was computed for (a
      // verdict is shape-dependent). Declared sample shapes are what the probe
      // uses when a row has them; an indirect row's synthesized index geometry
      // stays the harness's own in-range construction.
      if (!spec->sampleInputShapes.empty() || spec->sourceCoordKind != SourceCoordKind::INDIRECT) {
        const auto shapes = kernelCoverageProbeInputShapes(spec, 0);
        for (size_t i = 0; i < shapes.size(); ++i) {
          out << "COVERAGE_BUILD_SAMPLE_SHAPE " << row.rowName << " " << i << " " << shapes[i].size();
          for (LongType d : shapes[i]) out << " " << d;
          out << "\n";
        }
      }
      // COVERAGE_EXTENT_SAMPLE_LITERAL_INT lines (COVERAGE_BUILD_LITERAL_INT's grammar) for a swept alternative's own
      // literal operands, under its census row token: they replace the row's for that call
      // (KernelCatalogConstruction.literalIntsOfToken).
      const auto writeExtentLiterals = [&out](const std::string& label,
                                              const std::vector<LiteralIntInputSpec>& literals) {
        for (size_t k = 0; k < literals.size(); ++k) {
          const LiteralIntInputSpec& lit = literals[k];
          const std::string dtypeCode = nativeCoverageDtypeName(lit.dtype);
          if (dtypeCode == kNoCoverageDtypeToken) {
            const std::string message = "coverage build literal-int: " + label + " operand " +
                                        std::to_string(lit.operandIndex) + " pins dtype " +
                                        DataTypeUtils::asString(lit.dtype) + ", which has no coverage dtype code";
            THROW_EXCEPTION(message.c_str());
          }
          out << "COVERAGE_EXTENT_SAMPLE_LITERAL_INT " << label << " " << k << " " << lit.operandIndex << " " << dtypeCode
              << " " << lit.shape.size();
          for (int64_t s : lit.shape) out << " " << s;
          out << " " << lit.values.size();
          for (int64_t v : lit.values) out << " " << v;
          out << "\n";
        }
      };
      // ADR-0194: each alternative extent set's operand shapes, under the set's census row token (extentSetLabel), so a
      // parity harness builds the call each COVERAGE_EXTENT_CELL verdict is about, and (6f) the literal operands of a
      // set that states its own (speculative_verify's K = 4 draft ids). Every other sample argument is the row's own
      // (the lines above).
      //   COVERAGE_EXTENT_SAMPLE_SHAPE <row>@alt<i> <operandIndex> <rank> <dims...>
      //   COVERAGE_EXTENT_SAMPLE_LITERAL_INT <row>@alt<i> <index> <operandIndex> <dtypeCode> <shapeRank> <shape...>
      //     <valueCount> <values...>
      for (size_t a = 0; a < spec->alternativeSampleInputShapes.size(); ++a) {
        const KernelSpec setRow = alternativeSampleRow(*spec, a);
        const auto setShapes = kernelCoverageProbeInputShapes(&setRow, 0);
        for (size_t i = 0; i < setShapes.size(); ++i) {
          out << "COVERAGE_EXTENT_SAMPLE_SHAPE " << extentSetLabel(row.rowName, a) << " " << i << " "
              << setShapes[i].size();
          for (LongType d : setShapes[i]) out << " " << d;
          out << "\n";
        }
        // ADR-0194 6e: a set that states a longer call (a convolution with its bias) states its operand count too, as
        // a RowGraph alternative does below, so a parity harness issues that call, not one at the row's own arity.
        //   COVERAGE_EXTENT_SAMPLE_ARITY <row>@alt<i> <numInputs>
        if (kernelCoverageProbeArity(&setRow) != kernelCoverageProbeArity(spec))
          out << "COVERAGE_EXTENT_SAMPLE_ARITY " << extentSetLabel(row.rowName, a) << " "
              << kernelCoverageProbeArity(&setRow) << "\n";
        if (a < spec->alternativeSampleLiterals.size() && !spec->alternativeSampleLiterals[a].empty())
          writeExtentLiterals(extentSetLabel(row.rowName, a), setRow.literalIntInputs);
        // A set that states its own TArgs (KernelSpec::alternativeSampleTArgs: scalar CompareAndSet's second mode)
        // states the whole list its probe slot passes, as a RowGraph alternative does below.
        //   COVERAGE_EXTENT_SAMPLE_TARGS <row>@alt<i> <count> <values...>
        if (a < spec->alternativeSampleTArgs.size() && !spec->alternativeSampleTArgs[a].empty()) {
          NativeSlot setSlot;
          buildKernelCoverageProbeSlot(&setRow, setSlot);
          const int numTArgs = setSlot.args.tArgs != nullptr ? setSlot.args.numTArgs : 0;
          std::ostringstream tArgValues;
          tArgValues.precision(17);
          for (int t = 0; t < numTArgs; ++t) tArgValues << " " << setSlot.args.tArgs[t];
          out << "COVERAGE_EXTENT_SAMPLE_TARGS " << extentSetLabel(row.rowName, a) << " " << numTArgs
              << tArgValues.str() << "\n";
        }
        // A set that states its own BArgs (KernelSpec::alternativeSampleBArgs: lstmLayer's bias/state flags)
        // states the whole list its probe slot passes so parity harnesses invoke the exact call form.
        //   COVERAGE_EXTENT_SAMPLE_BARGS <row>@alt<i> <count> <0|1...>
        if (a < spec->alternativeSampleBArgs.size() && !spec->alternativeSampleBArgs[a].empty()) {
          NativeSlot setSlot;
          buildKernelCoverageProbeSlot(&setRow, setSlot);
          const int numBArgs = setSlot.args.bArgs != nullptr ? setSlot.args.numBArgs : 0;
          out << "COVERAGE_EXTENT_SAMPLE_BARGS " << extentSetLabel(row.rowName, a) << " " << numBArgs;
          for (int b = 0; b < numBArgs; ++b) out << " " << (setSlot.args.bArgs[b] ? 1 : 0);
          out << "\n";
        }
      }
      // ADR-0141 (2026-11-27): each RowGraph of a row that declares several (rowGraphAlternativesOf), under its census
      // row token "<row>@<selector>", as the complete call its COVERAGE_EXTENT_CELL verdicts are about. That call is
      // the graph's sample row (rowGraphSampleRow) as the native probe builds it, so a parity harness issues exactly
      // it.
      //   COVERAGE_EXTENT_SAMPLE_SHAPE <row>@<selector> <operandIndex> <rank> <dims...>     every operand
      //   COVERAGE_EXTENT_SAMPLE_ARITY <row>@<selector> <numInputs>
      //   COVERAGE_EXTENT_SAMPLE_TARGS <row>@<selector> <count> <values...>                 the probe slot's; 0: none
      //   COVERAGE_EXTENT_SAMPLE_LITERAL_INT <row>@<selector> <index> <operandIndex> <dtypeCode> <shapeRank>
      //     <shape...> <valueCount> <values...>                                            COVERAGE_BUILD_LITERAL_INT's
      //   COVERAGE_EXTENT_SAMPLE_BARGS <row>@<selector> <count> <0|1...>                    a graph that declares its own
      //   COVERAGE_EXTENT_SAMPLE_NO_IARGS <row>@<selector>                                  a graph whose call passes none
      // The graph's iArgs are its cells' COVERAGE_EXTENT_CALL_FORM (forEachSweptCell), or none at all under a NO_IARGS
      // line. Every other argument is the row's own (the lines above). The literal and bArg lines are a graph's own
      // whole list, replacing the row's; a graph that declares none writes none and keeps the row's
      // (rowGraphSampleRow).
      for (const RowGraphAlternative& graph : rowGraphAlternativesOf(*spec)) {
        const std::string label = row.rowName + "@" + graph.selector;
        const auto graphShapes = kernelCoverageProbeInputShapes(&graph.row, 0);
        for (size_t i = 0; i < graphShapes.size(); ++i) {
          out << "COVERAGE_EXTENT_SAMPLE_SHAPE " << label << " " << i << " " << graphShapes[i].size();
          for (LongType d : graphShapes[i]) out << " " << d;
          out << "\n";
        }
        NativeSlot graphSlot;
        buildKernelCoverageProbeSlot(&graph.row, graphSlot);
        out << "COVERAGE_EXTENT_SAMPLE_ARITY " << label << " " << graphSlot.wiring.numInputs << "\n";
        const int numTArgs = graphSlot.args.tArgs != nullptr ? graphSlot.args.numTArgs : 0;
        std::ostringstream tArgValues;
        tArgValues.precision(17);
        for (int t = 0; t < numTArgs; ++t) tArgValues << " " << graphSlot.args.tArgs[t];
        out << "COVERAGE_EXTENT_SAMPLE_TARGS " << label << " " << numTArgs << tArgValues.str() << "\n";
        if (graph.declaresLiterals) writeExtentLiterals(label, graph.row.literalIntInputs);
        if (graph.statesBArgs) {
          const int numBArgs = graphSlot.args.bArgs != nullptr ? graphSlot.args.numBArgs : 0;
          out << "COVERAGE_EXTENT_SAMPLE_BARGS " << label << " " << numBArgs;
          for (int b = 0; b < numBArgs; ++b) out << " " << (graphSlot.args.bArgs[b] ? 1 : 0);
          out << "\n";
        }
        if (graph.passesNoIArgs) out << "COVERAGE_EXTENT_SAMPLE_NO_IARGS " << label << "\n";
      }
      // The type the probe gives each operand that does not take the swept
      // dtype (kernelCoverageProbeInputTypes: a gradient that stays floating
      // under a BOOL cell, an INT64 index, a BOOL condition), for every swept
      // dtype, so a harness types the call the verdict was computed for
      // instead of deriving the type again from the op's name. A literal
      // operand's type is on its COVERAGE_BUILD_LITERAL_INT line.
      //   COVERAGE_BUILD_SAMPLE_DTYPE <row> <sweptDtype> <operandIndex> <dtype>
      {
        // The same vocabulary as a literal operand's code above (KDT codes plus
        // the native-only F8/F8_E5M2/UTF* names), so an FP8 operand reads back
        // through dtypeFromCode instead of as a long type name.
        const auto dtypeToken = [](DataType type) {
          const std::string code = nativeCoverageDtypeName(type);
          return code == kNoCoverageDtypeToken ? DataTypeUtils::asString(type) : code;
        };
        const uint32_t swept = effectiveKernelSpecDtypes(spec);
        // Include any higher-arity optional operands declared by alternativeSampleInputShapes or RowGraph
        // alternatives (e.g. fp8_matmul's optional float bias at input 4) so COVERAGE_BUILD_SAMPLE_DTYPE reports
        // their probe dtypes alongside the base sample's operands.
        int maxSampleArity = sampleSlot.wiring.numInputs;
        for (size_t a = 0; a < spec->alternativeSampleInputShapes.size(); ++a) {
          const KernelSpec setRow = alternativeSampleRow(*spec, a);
          const int setArity = kernelCoverageProbeArity(&setRow);
          if (setArity > maxSampleArity) maxSampleArity = setArity;
        }
        for (const RowGraphAlternative& graph : rowGraphAlternativesOf(*spec)) {
          const int graphArity = kernelCoverageProbeArity(&graph.row);
          if (graphArity > maxSampleArity) maxSampleArity = graphArity;
        }
        for (const auto& bit : kernelDTypeBitNames()) {
          if ((swept & bit.first) == 0) continue;
          const DataType dt = kernelDTypeBitToDataType(bit.first);
          const std::vector<DataType> types = kernelCoverageProbeInputTypes(spec, dt, maxSampleArity);
          for (size_t i = 0; i < types.size(); ++i) {
            if (types[i] == dt) continue;
            bool literal = false;
            for (const auto& lit : spec->literalIntInputs)
              if (lit.operandIndex == static_cast<int>(i)) literal = true;
            if (!literal && static_cast<int>(i) >= sampleSlot.wiring.numInputs) {
              for (const auto& altLits : spec->alternativeSampleLiterals)
                for (const auto& lit : altLits)
                  if (lit.operandIndex == static_cast<int>(i)) literal = true;
            }
            if (!literal)
              out << "COVERAGE_BUILD_SAMPLE_DTYPE " << row.rowName << " " << bit.second << " " << i << " "
                  << dtypeToken(types[i]) << "\n";
          }
          // The row's declared edges (KernelSpec::operandEdges) for each runtime data operand,
          // declared-value operands included (an explicit list overlays them; kernelSpecOperandEdgeValues
          // keeps a -1 list off them), resolved at the type the probe gives that operand, so a parity
          // harness builds the operand the reference report's "<variant>/edges" cell holds:
          //   COVERAGE_BUILD_SAMPLE_EDGES <row> <sweptDtype> <operandIndex> <phase> <count> <values...>
          // Values are hexfloat, NaN, Infinity or -Infinity (Java's Double.parseDouble reads each).
          if (spec->operandEdges.empty()) continue;
          const int indexOperand =
              spec->sourceCoordKind == SourceCoordKind::INDIRECT ? spec->indexMovement.indexOperand : -1;
          const size_t baseArity = static_cast<size_t>(std::max(0, sampleSlot.wiring.numInputs));
          for (size_t i = 0; i < std::min(types.size(), baseArity); ++i) {
            const int operand = static_cast<int>(i);
            if (operand == indexOperand) continue;
            if (kernelCoverageSampleOperandSource(spec, operand) != SampleOperandSource::RUNTIME) continue;
            bool literal = false;
            for (const auto& lit : spec->literalIntInputs)
              if (lit.operandIndex == operand) literal = true;
            if (literal) continue;
            int phase = 0;
            const std::vector<double> edges = kernelSpecOperandEdgeValues(*spec, operand, types[i], phase);
            if (edges.empty()) continue;
            out << "COVERAGE_BUILD_SAMPLE_EDGES " << row.rowName << " " << bit.second << " " << i << " " << phase
                << " " << edges.size();
            for (double v : edges) {
              if (std::isnan(v)) {
                out << " NaN";
              } else if (std::isinf(v)) {
                out << (v > 0 ? " Infinity" : " -Infinity");
              } else {
                std::ostringstream hex;
                hex << std::hexfloat << v;
                out << " " << hex.str();
              }
            }
            out << "\n";
          }
        }
      }
      // A string argument is the rest of its line.
      for (size_t i = 0; i < spec->sampleStringArgs.size(); ++i)
        out << "COVERAGE_BUILD_SAMPLE_STRING " << row.rowName << " " << i << " " << spec->sampleStringArgs[i] << "\n";
      // The row's declared runtime sample values (KernelSpec::sampleInputValues), one line per operand that declares
      // them, in declaration order: the content the native probe and the reference VALUES cell give that operand
      // (fillDeclaredSampleOperands), so a parity harness builds the call the verdict was computed for instead of the
      // generic sweep (a value-domain operand: the modelopt linears' scales, betainc's x). Values are hexfloat, NaN,
      // Infinity or -Infinity, as on the EDGES line:
      //   COVERAGE_BUILD_SAMPLE_VALUES <row> <operandIndex> <count> <values...>
      for (size_t i = 0; i < spec->sampleInputValues.size(); ++i) {
        const std::vector<double>& declared = spec->sampleInputValues[i];
        if (declared.empty()) continue;
        out << "COVERAGE_BUILD_SAMPLE_VALUES " << row.rowName << " " << i << " " << declared.size();
        for (double v : declared) {
          if (std::isnan(v)) {
            out << " NaN";
          } else if (std::isinf(v)) {
            out << (v > 0 ? " Infinity" : " -Infinity");
          } else {
            std::ostringstream hex;
            hex << std::hexfloat << v;
            out << " " << hex.str();
          }
        }
        out << "\n";
      }
    }
  }
  // ADR-0194 section 6d golden: the central compilation identity (CompilationIdentity, EmissionIdentity.h) of a
  // one-slot segment over the row's sample call, for the first registered row of each KernelCategory at every dtype
  // it sweeps, on the default DeviceProfile (no live device, so the line is the same on every host). A change to the
  // descriptor walk or to what a sample call describes changes the line.
  //   NNAPI_IDENTITY <row> <dtype> <hex> v3=<hex>     v3=: the same bytes under the v3 walk (CompilationIdentity::v3AuditHex)
  //   NNAPI_IDENTITY <row> <dtype> THROWS <what>     the sample call itself threw (the answer, not an error)
  {
    const DeviceProfile sampleDevice;
    std::set<int> categories;
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      if (spec == nullptr || !categories.insert(static_cast<int>(spec->category)).second) continue;
      const uint32_t swept = effectiveKernelSpecDtypes(spec);
      for (const auto& bit : kernelDTypeBitNames()) {
        if ((swept & bit.first) == 0) continue;
        const DataType dt = kernelDTypeBitToDataType(bit.first);
        out << "NNAPI_IDENTITY " << spec->name << " " << bit.second << " ";
        try {
          const ErrorContextProbeGuard callerError;
          CompilationIdentity identity(0, 0);
          identity.add(compilationSlotDescriptor(dispatchSlot(describeRowSample(*spec, dt, sampleDevice))));
          out << identity.hex() << " v3=" << identity.v3AuditHex() << "\n";
        } catch (const std::exception& e) {
          out << "THROWS " << coverageToken(e.what()) << "\n";
        }
      }
    }
  }
  // ADR-0194 section 6g witness: calls of a slice-gradient row (KernelSpec::sliceWindowScatter) can differ only in
  // their window control values while sharing one x shape, one dL/dz shape, one rank and one mask structure. Such calls
  // resolve one program and one compilation identity. Here x is [6, 5] and every call's window is [2, 5]:
  // - rows {1, 2} and {3, 4}, plus the begin-masked {0, 1};
  // - for strided_slice_bp, also {0, 3} at stride 3 and {4, 2} at stride -2;
  // - the columns are whole.
  //   SLICE_WINDOW_IDENTITY <row> <call> program=<name> compiled=<hex>
  //   SLICE_WINDOW_IDENTITY <row> <call> DECLINED <why>     the call did not describe the window program
  //   SLICE_WINDOW_IDENTITY <row> <call> THROWS <what>
  {
    struct WindowCall {
      const char* label;
      std::vector<LongType> iArgs;
    };
    const DeviceProfile sampleDevice;
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      if (spec == nullptr || !spec->sliceWindowScatter) continue;
      const bool masked = spec->layoutSliceArgs == LayoutSliceArgs::MASKED_BEGIN_END_STRIDE;
      // strided_slice_bp: [begin_mask, ellipsis, end_mask, new_axis, shrink, b0, b1, e0, e1, s0, s1].
      // slice_bp: [b0, b1, size0, size1].
      const std::vector<WindowCall> calls =
          masked ? std::vector<WindowCall>{{"begin1", {0, 0, 0, 0, 0, 1, 0, 3, 5, 1, 1}},
                                           {"begin3", {0, 0, 0, 0, 0, 3, 0, 5, 5, 1, 1}},
                                           {"beginMasked", {1, 0, 0, 0, 0, 4, 0, 2, 5, 1, 1}},
                                           {"stride3", {0, 0, 0, 0, 0, 0, 0, 6, 5, 3, 1}},
                                           {"strideMinus2", {0, 0, 0, 0, 0, 4, 0, 1, 5, -2, 1}}}
                 : std::vector<WindowCall>{{"begin1", {1, 0, 2, -1}}, {"begin3", {3, 0, 2, 5}}, {"begin0", {0, 0, 2, 5}}};
      for (const WindowCall& call : calls) {
        out << "SLICE_WINDOW_IDENTITY " << spec->name << " " << call.label << " ";
        try {
          const ErrorContextProbeGuard callerError;
          SlotDescriptor slot = describeRowSample(*spec, DataType::FLOAT32, sampleDevice);
          if (slot.inputs.size() != 2 || slot.outputs.size() != 1) {
            out << "DECLINED " << coverageToken("the row's sample is not the (x, dL/dz) -> dL/dx call") << "\n";
            continue;
          }
          const auto dense = [](SlotOperand& operand, const std::vector<LongType>& shape) {
            operand.shape = shape;
            operand.strides.assign(shape.size(), 1);
            for (size_t k = shape.size(); k-- > 1;) operand.strides[k - 1] = operand.strides[k] * shape[k];
            operand.order = 'c';
          };
          dense(slot.inputs[0], {6, 5});
          dense(slot.inputs[1], {2, 5});
          dense(slot.outputs[0], {6, 5});
          slot.iArgs = call.iArgs;
          const RowDispatch d = dispatchSlot(slot);
          if (d.kind != RowProgramKind::MAP || !d.hasProgram()) {
            out << "DECLINED " << coverageToken(d.nativeReason.empty() ? "no slice-window MAP" : d.nativeReason)
                << "\n";
            continue;
          }
          CompilationIdentity identity(0, 0);
          identity.add(compilationSlotDescriptor(d));
          out << "program=" << coverageToken(programIdentityName(d.programSpec)) << " compiled=" << identity.hex()
              << "\n";
        } catch (const std::exception& e) {
          out << "THROWS " << coverageToken(e.what()) << "\n";
        }
      }
    }
  }
  // ADR-0194 section 6h witness (R5): a token row's whole-space program asks the same expression sources at each of
  // its alternative extent sets as at its own sample -- programExprSources on the WHOLE presentation under every subset
  // of the LANE conditions programExprLaneConditionsNamed names, compared source by source: the site, the input count,
  // the predicate, the bound compute / storage / scalar types and row_dispatch::sameGraphStructure. That is the
  // structural identity of an extent-independent program (speculative_verify's K draft rounds are tensor ops over the
  // [K] axis, never unrolled); whether a lane's compiled ARTIFACT is the same across extents is the section's open
  // item. One line per (set, swept dtype) of a TOKEN_SAMPLER / TOKEN_FILTER row that declares extent sets:
  //   WHOLE_PROGRAM_STRUCTURE <row>@alt<i> <dtype> SAME subsets=<n> sources=<n>
  //   WHOLE_PROGRAM_STRUCTURE <row>@alt<i> <dtype> DIFFERS <what>
  //   WHOLE_PROGRAM_STRUCTURE <row>@alt<i> <dtype> UNDECLARED <why>
  //   WHOLE_PROGRAM_STRUCTURE <row>@alt<i> <dtype> THROWS <what>
  //   WHOLE_PROGRAM_STRUCTURE <row>@own <dtype> THROWS <what>     the row's own sample did not describe
  {
    const DeviceProfile sampleDevice;
    const auto sameSource = [](const ProgramExprSource& a, const ProgramExprSource& b) {
      return a.inputs == b.inputs && a.predicate == b.predicate && std::string(a.site) == std::string(b.site) &&
             a.types.compute == b.types.compute && a.types.storage == b.types.storage &&
             a.types.storageOnly == b.types.storageOnly && a.types.scalars == b.types.scalars &&
             a.types.inputQuantFormats == b.types.inputQuantFormats &&
             a.inputBounds.size() == b.inputBounds.size() && row_dispatch::sameGraphStructure(a.graph, b.graph);
    };
    for (const KernelSpec* spec : KernelSpecRegistry::getInstance().all()) {
      if (spec == nullptr || spec->alternativeSampleInputShapes.empty()) continue;
      const uint32_t admitted = kernelCoverageNativeDtypeMask(spec);
      bool tokenRow = true;
      for (const auto& bit : kernelDTypeBitNames()) {
        if (!tokenRow) break;
        if ((admitted & bit.first) == 0) continue;
        const DataType dtype = kernelDTypeBitToDataType(bit.first);
        if (dtype == DataType::UNKNOWN) continue;
        try {
          const ErrorContextProbeGuard rowError;
          const SlotDescriptor ownSlot = describeRowSample(*spec, dtype, sampleDevice);
          if (!ownSlot.rejection.empty()) continue;
          const RowDispatch own = dispatchSlot(ownSlot);
          if (own.kind != RowProgramKind::TOKEN_SAMPLER && own.kind != RowProgramKind::TOKEN_FILTER) {
            tokenRow = false;
            continue;
          }
          const std::vector<ProgramCondition> named =
              programExprLaneConditionsNamed(own, ProgramLanePresentation::WHOLE);
          for (size_t a = 0; a < spec->alternativeSampleInputShapes.size(); ++a) {
            out << "WHOLE_PROGRAM_STRUCTURE " << extentSetLabel(spec->name, a) << " " << bit.second << " ";
            try {
              const ErrorContextProbeGuard callerError;
              const KernelSpec setRow = alternativeSampleRow(*spec, a);
              const SlotDescriptor setSlot = describeRowSample(setRow, dtype, sampleDevice);
              if (!setSlot.rejection.empty()) {
                out << "UNDECLARED " << coverageToken(setSlot.rejection) << "\n";
                continue;
              }
              const RowDispatch set = dispatchSlot(setSlot);
              if (programExprLaneConditionsNamed(set, ProgramLanePresentation::WHOLE) != named) {
                out << "DIFFERS lane-conditions\n";
                continue;
              }
              std::string verdict;
              size_t sources = 0;
              const size_t subsets = static_cast<size_t>(1) << named.size();
              for (size_t mask = 0; mask < subsets && verdict.empty(); ++mask) {
                std::set<ProgramCondition> lane;
                for (size_t i = 0; i < named.size(); ++i)
                  if (((mask >> i) & 1) != 0) lane.insert(named[i]);
                bool ownDeclared = false;
                bool setDeclared = false;
                const std::vector<ProgramExprSource> ownSources =
                    programExprSources(own, ProgramLanePresentation::WHOLE, lane, &ownDeclared);
                const std::vector<ProgramExprSource> setSources =
                    programExprSources(set, ProgramLanePresentation::WHOLE, lane, &setDeclared);
                if (!ownDeclared || !setDeclared) {
                  verdict = "UNDECLARED expr-sources-undeclared";
                } else if (ownSources.size() != setSources.size()) {
                  verdict = "DIFFERS subset" + std::to_string(mask) + ":sources:" + std::to_string(ownSources.size()) +
                            "!=" + std::to_string(setSources.size());
                } else {
                  for (size_t s = 0; s < ownSources.size() && verdict.empty(); ++s)
                    if (!sameSource(ownSources[s], setSources[s]))
                      verdict = "DIFFERS subset" + std::to_string(mask) + ":source" + std::to_string(s) + ":" +
                                coverageToken(ownSources[s].site);
                  sources += ownSources.size();
                }
              }
              if (verdict.empty())
                verdict = "SAME subsets=" + std::to_string(subsets) + " sources=" + std::to_string(sources);
              out << verdict << "\n";
            } catch (const std::exception& e) {
              out << "THROWS " << coverageToken(e.what()) << "\n";
            }
          }
        } catch (const std::exception& e) {
          out << "WHOLE_PROGRAM_STRUCTURE " << spec->name << "@own " << bit.second << " THROWS "
              << coverageToken(e.what()) << "\n";
        }
      }
    }
  }
  // ADR-0194 witness (ruling a6ef380a): a composite's row-call part reads its SCALAR_INTEGRAL values from the
  // composite's own SHAPE_TABLE. So calls of trace that differ only in the input's last two extents (M, N) describe the
  // composite and resolve the same part programs. x = [2, M, N] at (3, 5), (3, 7) and (3, 4); every call's output
  // is [2].
  //   ROWCALL_PART_IDENTITY <row> <call> parts=<program,...> sources=<n> table=<0|1>
  //   ROWCALL_PART_IDENTITY <row> <call> DECLINED <why>    the call did not describe the composite
  //   ROWCALL_PART_IDENTITY <row> <call> THROWS <what>
  {
    const DeviceProfile sampleDevice;
    const KernelSpec* trace = KernelSpecRegistry::getInstance().find("trace");
    const std::vector<std::pair<std::string, std::vector<LongType>>> calls = {
        {"m3n5", {2, 3, 5}}, {"m3n7", {2, 3, 7}}, {"m3n4", {2, 3, 4}}};
    for (const auto& call : calls) {
      if (trace == nullptr) break;
      out << "ROWCALL_PART_IDENTITY trace " << call.first << " ";
      try {
        const ErrorContextProbeGuard callerError;
        SlotDescriptor slot = describeRowSample(*trace, DataType::FLOAT32, sampleDevice);
        if (slot.inputs.size() != 1 || slot.outputs.size() != 1) {
          out << "DECLINED " << coverageToken("the row's sample is not the x -> trace(x) call") << "\n";
          continue;
        }
        const auto dense = [](SlotOperand& operand, const std::vector<LongType>& shape) {
          operand.shape = shape;
          operand.strides.assign(shape.size(), 1);
          for (size_t k = shape.size(); k-- > 1;) operand.strides[k - 1] = operand.strides[k] * shape[k];
          operand.order = 'c';
        };
        dense(slot.inputs[0], call.second);
        dense(slot.outputs[0], {2});
        const RowDispatch d = dispatchSlot(slot);
        if (d.kind != RowProgramKind::ROW_GRAPH || !d.hasProgram()) {
          out << "DECLINED " << coverageToken(d.nativeReason.empty() ? "no ROW_GRAPH program" : d.nativeReason)
              << "\n";
          continue;
        }
        bool table = false;
        for (size_t state = 0; state < d.runtimeState.size(); ++state)
          table = table || runtimeStateContent(d, state) == RuntimeStateContent::SHAPE_TABLE;
        out << "parts=";
        for (size_t p = 0; p < d.matmulParts.size(); ++p) {
          const KernelSpec* program = d.matmulParts[p].programSpec;
          out << (p ? "," : "") << (program != nullptr ? coverageToken(programIdentityName(program)) : std::string("-"));
        }
        out << " sources=" << d.integralScalarSources.size() << " table=" << (table ? 1 : 0) << "\n";
      } catch (const std::exception& e) {
        out << "THROWS " << coverageToken(e.what()) << "\n";
      }
    }
  }
  // A flattened part stage runs in the part's own index space (RowDispatchStages.cpp's appendPartStages,
  // KernelStage::spaceStated), rank 0 included. matmul_bp_bp's eps-scalar vector branch
  // (kMatmulBpBpEpsScalarVectorGraph: x, y, gradDldx, gradDldy [6], eps rank 0) writes rank-0 intermediates (its two
  // sums, their add and its alpha scaling) beside two [6] real outputs. For every flattened part stage, the space
  // every lane resolves (stageOutputShape over the composite's kernel) and the part's own result:
  //   ROWCALL_PART_SPACE matmul_bp_bp vector outputs=<shape>,<shape>,...
  //   ROWCALL_PART_SPACE matmul_bp_bp vector stage=<s> part=<p> lanes=<shape> own=<shape>
  //   ROWCALL_PART_SPACE matmul_bp_bp vector DECLINED <why> | THROWS <what>
  // A shape is [e0,e1,...]; [] is rank 0.
  {
    const auto shapeText = [](const std::vector<LongType>& shape) {
      std::string text = "[";
      for (size_t k = 0; k < shape.size(); ++k) text += (k ? "," : "") + std::to_string(shape[k]);
      return text + "]";
    };
    const KernelSpec* matmulBpBp = KernelSpecRegistry::getInstance().find("matmul_bp_bp");
    if (matmulBpBp != nullptr) {
      out << "ROWCALL_PART_SPACE matmul_bp_bp vector ";
      try {
        const ErrorContextProbeGuard callerError;
        const DeviceProfile sampleDevice;
        SlotDescriptor slot = describeRowSample(*matmulBpBp, DataType::FLOAT32, sampleDevice);
        if (slot.inputs.size() != 5 || slot.outputs.size() != 3) {
          out << "DECLINED " << coverageToken("the row's sample is not the five-input, three-output matmul_bp_bp call")
              << "\n";
        } else {
          const auto dense = [](SlotOperand& operand, const std::vector<LongType>& shape) {
            operand.shape = shape;
            operand.strides.assign(shape.size(), 1);
            for (size_t k = shape.size(); k-- > 1;) operand.strides[k - 1] = operand.strides[k] * shape[k];
            operand.order = 'c';
          };
          for (const int input : {0, 1, 3, 4}) dense(slot.inputs[static_cast<size_t>(input)], {6});
          dense(slot.inputs[2], {});
          dense(slot.outputs[0], {6});
          dense(slot.outputs[1], {6});
          dense(slot.outputs[2], {});
          const RowDispatch d = dispatchSlot(slot);
          const KernelStages stages = d.hasProgram() ? dispatchStages(d, LaneTableTraits{}) : KernelStages{};
          if (!d.hasProgram()) {
            out << "DECLINED " << coverageToken(d.nativeReason.empty() ? "no program" : d.nativeReason) << "\n";
          } else if (d.matmulParts.empty()) {
            out << "DECLINED " << coverageToken("the program has no composed parts") << "\n";
          } else if (!stages.ok()) {
            out << "DECLINED " << coverageToken(stages.rejection) << "\n";
          } else {
            out << "outputs=";
            for (size_t k = 0; k < d.slot.outputs.size(); ++k) out << (k ? "," : "") << shapeText(d.slot.outputs[k].shape);
            out << "\n";
            const DispatchKernel kernel = dispatchKernelOf(d);
            for (size_t s = 0; s < stages.stages.size(); ++s) {
              const KernelStage& stage = stages.stages[s];
              if (stage.composedStage < 0 || stage.part < 0 || static_cast<size_t>(stage.part) >= d.matmulParts.size())
                continue;
              const RowDispatch& part = d.matmulParts[static_cast<size_t>(stage.part)];
              if (part.slot.outputs.size() != 1) continue;
              out << "ROWCALL_PART_SPACE matmul_bp_bp vector stage=" << s << " part=" << stage.part
                  << " lanes=" << shapeText(stageOutputShape(kernel, stage))
                  << " own=" << shapeText(part.slot.outputs[0].shape) << "\n";
            }
          }
        }
      } catch (const std::exception& e) {
        out << "THROWS " << coverageToken(e.what()) << "\n";
      }
    }
  }
  // ADR-0141 "One strided element address", asked once at the slot (ADR-0201 deletion log): a call whose output is a
  // broadcast view -- a zero stride on an axis of extent > 1 -- describes no program (dispatchSlot), so every
  // registered lane declines it as NO_PROGRAM before its own tables are read; a JIT lane's execute-time check is a
  // second, independent backstop. The dense control is the same call with dense operands. add's FLOAT32 sample with
  // every operand [3, 4]:
  //   SLOT_BROADCAST_OUTPUT add dense program=<0|1>
  //   SLOT_BROADCAST_OUTPUT add broadcast program=<0|1> reason=<why>
  //   SLOT_BROADCAST_OUTPUT add lane=<engine> ADMITTED | NATIVE_REGION | DECLINED <cause>
  //   SLOT_BROADCAST_OUTPUT add dense DECLINED <why>          the row's sample did not describe
  //   SLOT_BROADCAST_OUTPUT add broadcast THROWS <what>
  {
    const DeviceProfile sampleDevice;
    const KernelSpec* add = KernelSpecRegistry::getInstance().find("add");
    if (add != nullptr) {
      try {
        const ErrorContextProbeGuard callerError;
        SlotDescriptor slot = describeRowSample(*add, DataType::FLOAT32, sampleDevice);
        if (!slot.rejection.empty() || slot.outputs.empty()) {
          out << "SLOT_BROADCAST_OUTPUT add dense DECLINED "
              << coverageToken(slot.rejection.empty() ? std::string("the row's sample has no output") : slot.rejection)
              << "\n";
        } else {
          const std::vector<LongType> shape = {3, 4};
          const auto dense = [&shape](SlotOperand& operand) {
            operand.shape = shape;
            operand.strides = {shape[1], 1};
            operand.order = 'c';
          };
          for (SlotOperand& input : slot.inputs) dense(input);
          for (SlotOperand& output : slot.outputs) dense(output);
          const RowDispatch control = dispatchSlot(slot);
          out << "SLOT_BROADCAST_OUTPUT add dense program=" << (control.hasProgram() ? 1 : 0) << "\n";
          slot.outputs[0].strides = {0, 1};
          const RowDispatch broadcast = dispatchSlot(slot);
          out << "SLOT_BROADCAST_OUTPUT add broadcast program=" << (broadcast.hasProgram() ? 1 : 0)
              << " reason=" << coverageToken(broadcast.nativeReason) << "\n";
          for (const RegisteredLaneTables& lane : registeredLaneTables()) {
            bool region = false;
            const RouteVerdict verdict = admitMemberOnLane(lane, broadcast, &region, nullptr);
            out << "SLOT_BROADCAST_OUTPUT add lane=" << coverageToken(lane.engine) << " "
                << (region ? std::string("NATIVE_REGION")
                           : verdict.empty() ? std::string("ADMITTED")
                                             : "DECLINED " + std::string(routeCauseName(verdict.cause())))
                << "\n";
          }
        }
      } catch (const std::exception& e) {
        out << "SLOT_BROADCAST_OUTPUT add broadcast THROWS " << coverageToken(e.what()) << "\n";
      }
    }
  }
  return out.str();
}

}  // namespace kernelspec
}  // namespace sd
