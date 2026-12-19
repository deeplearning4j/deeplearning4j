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

//
// TritonCompileScope.h's implementation. No CUDA/HIP/Level-Zero driver call,
// no MLIR/LLVM call -- target-neutral, same as TritonSegmentPlanner.cpp.
//

#include <config.h>

#include <graph/gpu/TritonCompileScope.h>

#if SD_HAS_TRITON_COMPILE_SCOPE

#include <array/NDArray.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/RoutingPolicySegmentHelpers.h>
#include <graph/kernelspec/KernelCategoryTokens.h>
#include <ops/declarable/OpDescriptor.h>
#include <ops/declarable/SmallIntegralControl.h>
#include <system/Environment.h>

#include <optional>
#include <sstream>

namespace sd {
namespace graph {

std::unordered_set<kernelspec::KernelCategory> parseTritonIncludeTypes(const std::string& csv) {
  std::unordered_set<kernelspec::KernelCategory> included;
  if (csv.empty()) return included;
  std::istringstream iss(csv);
  std::string token;
  while (std::getline(iss, token, ',')) {
    const size_t start = token.find_first_not_of(" \t");
    const size_t end = token.find_last_not_of(" \t");
    if (start == std::string::npos) continue;
    token = token.substr(start, end - start + 1);
    if (token == "ELEMENTWISE") {
      for (int i = 0; i < kernelspec::kKernelCategoryCount; ++i) {
        const auto c = static_cast<kernelspec::KernelCategory>(i);
        if (kernelspec::isPerElementCategory(c)) included.insert(c);
      }
      continue;
    }
    // A current category name or a pre-ADR-0141 section type real configs still write: the category vocabulary
    // is read in one place (KernelCategoryTokens.h), so this lane keeps no table of its own.
    const std::optional<kernelspec::KernelCategory> category = kernelspec::resolveKernelCategoryToken(token);
    if (category.has_value()) {
      included.insert(*category);
      continue;
    }
    DSP_DIAG(COMPILE, "TritonCompileScope: unknown include type '%s'", token.c_str());
  }
  return included;
}

bool tritonCategoryAlwaysNativeOrdered(kernelspec::KernelCategory category, kernelspec::LayoutExpansion layoutExpansion,
                                       kernelspec::SourceCoordKind sourceCoordKind) {
  if (category == kernelspec::KernelCategory::SHAPE_MANIPULATION) return true;
  if (category == kernelspec::KernelCategory::CONSTANT_GENERATION) return true;
  if (category != kernelspec::KernelCategory::DATA_MOVEMENT) return false;
  // Its real section depends on live-shape affordability this static
  // function never sees (ADR-0141's rowIsStaticallyTritonNativeOrdered plan
  // draws the same line for the gather/scatter family).
  if (sourceCoordKind == kernelspec::SourceCoordKind::INDIRECT) return false;
  switch (layoutExpansion) {
    case kernelspec::LayoutExpansion::CONCAT:
    case kernelspec::LayoutExpansion::STACK:
    case kernelspec::LayoutExpansion::SPLIT:
    case kernelspec::LayoutExpansion::UNSTACK:
    case kernelspec::LayoutExpansion::SPLIT_V:
    case kernelspec::LayoutExpansion::TILE:
    case kernelspec::LayoutExpansion::REPEAT:
      return false;
    default:
      return true;
  }
}

TritonScopePolicy tritonLiveScopePolicy() {
  auto& env = Environment::getInstance();
  TritonScopePolicy policy;
  policy.compileAll = env.tritonCompileAll();
  policy.includedTypes = parseTritonIncludeTypes(env.tritonIncludeTypes());
  return policy;
}

TritonScopePolicy tritonDefaultScopePolicy() { return TritonScopePolicy{}; }

bool tritonSlotLiftedByRoutingPolicy(const NativeSlot& slot, NDArray* const* outputSlots, int totalOutputSlots) {
  // graphLaneRoutingPin owns the (identity key, dtypeToken, device) derivation and the
  // lock-free "no rules set" fast path; nothing is re-derived here. `prefers` is true for a
  // pin (no native listed) and for an ordered preference that lists a graph backend ahead of
  // native (`triton,native`); a rule that lists native first prefers nothing.
  return graphLaneRoutingPin(slot, representativeOutputDtype(slot, outputSlots, totalOutputSlots)).prefers;
}

// A row whose typed program is a stateful draw or token-sampler program: a
// CONSTANT_GENERATION RNG row (a Philox stream, ADR-0126/0130) or a
// DATA_MOVEMENT token sampler/filter. The native-ordered category rules exist
// for FILL/IOTA constants (whose element counts differ from the data ops a
// merged kernel would share) and for layout DATA_MOVEMENT with no section
// program; neither describes these, which are single-member dispatches the
// lanes compile from the central RandomGenerationContract / token programs
// (ADR-0141). Decided from the row's program, not its KernelCategory.
static bool tritonStatefulProgramRow(const kernelspec::KernelSpec* row) {
  if (row == nullptr) return false;
  return (row->category == kernelspec::KernelCategory::CONSTANT_GENERATION &&
          row->constantGenExpansion == kernelspec::ConstantGenExpansion::RNG) ||
         (row->category == kernelspec::KernelCategory::DATA_MOVEMENT &&
          (row->tokenSamplerExpansion != kernelspec::TokenSamplerExpansion::NONE ||
           row->spatialTransformOp != kernelspec::SpatialTransformerKind::NONE));
}

std::string tritonCompileScopeRejection(const kernelspec::KernelSpec* row, const TritonScopePolicy& policy,
                                        bool liftedByRoutingPolicy) {
  if (row == nullptr) return "";
  const kernelspec::KernelCategory category = row->category;
  // MATMUL is outside the default scope like every non-per-element category (ADR-0136 B.6b: decode
  // MATMUL under Triton cost 9.5%), and compiles only when compileAll with no include list, an
  // explicit include, or an ADR-0167 rule asks for it -- with graph capture on or off. Its replay
  // refreshes the same indirect arg table every Triton stage kernel uses (refreshArgTablesForReplay
  // checks every tensor argument, external and internal), with no split-K, atomics, autotuning or
  // launch-time host scalars (ADR-0141, MATMUL under capture).

  // ADR-0167: a rule that pins the slot to graph backends (forbids native) or lists a graph backend
  // ahead of native overrides the default scope, exactly as an explicit tritonIncludeTypes entry
  // always did. The ordered form stays non-fail-closed: native remains a legitimate later choice.
  if (liftedByRoutingPolicy) return "";

  const bool explicitlyIncluded = policy.includedTypes.count(category) != 0;

  // Draw and token-sampler programs are in the default scope; only an explicit
  // include list that leaves their category out keeps them native.
  if (tritonStatefulProgramRow(row)) {
    if (!policy.includedTypes.empty() && !explicitlyIncluded)
      return std::string("section category ") + kernelspec::kernelCategoryName(category) +
             " is not in tritonIncludeTypes";
    return "";
  }

  if (tritonCategoryAlwaysNativeOrdered(category, row->layoutExpansion, row->sourceCoordKind) && !explicitlyIncluded)
    return std::string("section category ") + kernelspec::kernelCategoryName(category) + " is always native-ordered";

  if (!policy.compileAll) {
    if (kernelspec::isPerElementCategory(category)) return "";
    return std::string("section category ") + kernelspec::kernelCategoryName(category) +
           " is not compiled by default (tritonCompileAll=false)";
  }

  if (!policy.includedTypes.empty() && !kernelspec::isPerElementCategory(category) && !explicitlyIncluded)
    return std::string("section category ") + kernelspec::kernelCategoryName(category) +
           " is not in tritonIncludeTypes";

  return "";
}

std::string tritonCompileScopeRejection(const kernelspec::KernelSpec* row) {
  return tritonCompileScopeRejection(row, tritonLiveScopePolicy(), false);
}

namespace {

bool tritonIncludeTypesExplicitlyNamesCategory(const std::string& csv, kernelspec::KernelCategory category) {
  if (csv.empty()) return false;
  const char* canonical = kernelspec::kernelCategoryName(category);
  if (canonical == nullptr || canonical[0] == '\0') return false;
  std::istringstream iss(csv);
  std::string token;
  while (std::getline(iss, token, ',')) {
    const size_t start = token.find_first_not_of(" \t");
    if (start == std::string::npos) continue;
    const size_t end = token.find_last_not_of(" \t");
    if (token.compare(start, end - start + 1, canonical) == 0) return true;
  }
  return false;
}

}  // namespace

std::string tritonCompileScopeRejection(const NativeSlot& slot, const kernelspec::KernelSpec* row,
                                        const TritonScopePolicy& policy, NDArray* const* outputSlots,
                                        int totalOutputSlots) {
  if (row == nullptr) return "";
  // HEAD parity (TritonGraphBackend_compile.cu): a legacy-ABI matmul row
  // whose caller requested a non-default arithmetic mode (SERIAL_FMA via
  // iArgs[3]) has no cuBLAS fallback at all, so the default-scope floor does
  // not apply to it.
  if (dsp::hasNonLegacyMatmulArithmetic(slot)) return "";
  const bool lifted = tritonSlotLiftedByRoutingPolicy(slot, outputSlots, totalOutputSlots);
  // A resolved zero-copy view producer (slotPhase.isViewProducer == true, e.g.
  // strided_slice/reshape/permute/expand_dims/squeeze that NativeDynamicShapePlan
  // already verified produces an alias view with zero device work) or a resolved
  // same-buffer identity alias (e.g. sd.identity output exports that warmup already
  // aliased to input 0 — matching RoutingPolicySegmentHelpers::slotRecordsDeviceWork)
  // must not be pulled into Triton as a GPU memory-copy kernel (which also triggers
  // alias-conflict D2D bounce copies to copy a buffer onto itself) solely because a
  // fine-grained pre-ADR-0141 token (e.g. GATHER/CONCAT/SPLIT/STACK -> DATA_MOVEMENT)
  // or compileAll matched its coarse category. Explicit segment overrides
  // (scopeLiftedByPin), ADR-0167 routing policy pins (lifted == true), and callers
  // that explicitly name the canonical category (e.g. "DATA_MOVEMENT" /
  // "SHAPE_MANIPULATION" / "ELEMENTWISE" in LaneUnderTest's catalogCategoryNames())
  // still compile it normally.
  bool resolvedIdentityAlias =
      slot.isIdentityOp() && !slot.hasOpTrait(sd::ops::OP_TRAIT_BACKWARD) &&
      slot.wiring.numInputs == 1 && slot.wiring.numOutputs >= 1 &&
      slot.wiring.inputSourceIndices != nullptr && slot.wiring.outputSlotIndices != nullptr;
  if (resolvedIdentityAlias) {
    const int inSrc = slot.wiring.inputSourceIndices[0];
    if (inSrc >= 0) {
      if (outputSlots == nullptr || inSrc >= totalOutputSlots || outputSlots[inSrc] == nullptr ||
          outputSlots[inSrc]->dataBuffer() == nullptr) {
        resolvedIdentityAlias = false;
      } else {
        NDArray* inArr = outputSlots[inSrc];
        for (int o = 0; o < slot.wiring.numOutputs; ++o) {
          const int outIdx = slot.wiring.outputSlotIndices[o];
          if (outIdx < 0 || outIdx >= totalOutputSlots || outputSlots[outIdx] == nullptr) {
            resolvedIdentityAlias = false;
            break;
          }
          NDArray* outArr = outputSlots[outIdx];
          if (outArr->dataBuffer() != inArr->dataBuffer() ||
              outArr->dataType() != inArr->dataType() ||
              outArr->offset() != inArr->offset()) {
            resolvedIdentityAlias = false;
            break;
          }
        }
      }
    } else {
      resolvedIdentityAlias = (slot.ident.opName == "identity" || slot.ident.opName == "noop");
    }
  }
  if (!lifted && (slot.slotPhase.isViewProducer || resolvedIdentityAlias) &&
      !tritonIncludeTypesExplicitlyNamesCategory(Environment::getInstance().tritonIncludeTypes(), row->category)) {
    return resolvedIdentityAlias
        ? "resolved zero-copy identity alias stays native (zero device work)"
        : "resolved zero-copy view producer stays native (zero device work)";
  }
  return tritonCompileScopeRejection(row, policy, lifted);
}

namespace {

// HEAD's isShapeControlArray (git show HEAD:libnd4j/include/graph/gpu/TritonGraphBackend_compile.cu, the
// lambda that fed slotOutputsShapeControl / slotAllInputsShapeControl): integral-or-BOOL dtype,
// `lengthOf() >= 0 && lengthOf() <= 64 && rankOf() <= 8`. That window is deliberately NOT
// OpDescriptor::isSmallIntegralControl's [1, 32] shape-cache window: a 33..64-element int tensor and an
// empty one both counted as shape bookkeeping at HEAD, and narrowing it would compile ops HEAD kept
// native. The dtype set is shared (isSmallIntegralControlBounded is the single implementation behind
// OpDescriptor::isSmallIntegralControl); only the bounds are this heuristic's own. The rank clause is
// not part of that shared predicate, so it is kept here (SD_MAX_RANK is 32, so it is not implied).
constexpr LongType kHeadShapeControlMinLength = 0;
constexpr LongType kHeadShapeControlMaxLength = 64;
constexpr int kHeadShapeControlMaxRank = 8;

bool isHeadShapeControlArray(NDArray* arr) {
  return arr != nullptr && arr->rankOf() <= kHeadShapeControlMaxRank &&
         sd::ops::isSmallIntegralControlBounded(arr->dataType(), arr->lengthOf(), kHeadShapeControlMinLength,
                                                kHeadShapeControlMaxLength);
}

// HEAD's slotLooksLikeShapeControl. Its two HEAD branches that both ended in
// `return slotAllInputsShapeControl(slot)` (value-dependent/data-dependent
// traits or not) are one return here.
bool slotLooksLikeShapeControl(const NativeSlot& slot, NDArray** outputSlots, int totalOutputSlots,
                               NDArray** externalInputs, int numExternalInputs) {
  const uint64_t traits = dsp::resolveSlotTraits(slot);
  // SHAPE_ONLY and VIEW_PRODUCING are always host-only / shape-control.
  if ((traits & (sd::ops::OP_TRAIT_SHAPE_ONLY_OUTPUT | sd::ops::OP_TRAIT_VIEW_PRODUCING)) != 0) return true;
  // CONSTANT_GENERATION is shape-control only together with VALUE_DEPENDENT_SHAPE
  // (range, linspace, create read host tensor values to size their output). A
  // plain fill (zeros_as, ones_as) is kernel-safe and belongs inside a Triton island.
  if ((traits & sd::ops::OP_TRAIT_CONSTANT_GENERATION) != 0 &&
      (traits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) != 0)
    return true;
  if (slot.wiring.numOutputs <= 0 || slot.wiring.numInputs <= 0) return false;
  for (int o = 0; o < slot.wiring.numOutputs; o++) {
    NDArray* out = dsp::resolveInputSourceArray(slot.wiring.outputSlotIndices[o], outputSlots, totalOutputSlots,
                                                externalInputs, numExternalInputs);
    if (!isHeadShapeControlArray(out)) return false;
  }
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    NDArray* in = dsp::resolveInputSourceArray(slot.wiring.inputSourceIndices[i], outputSlots, totalOutputSlots,
                                               externalInputs, numExternalInputs);
    if (!isHeadShapeControlArray(in)) return false;
  }
  return true;
}

}  // namespace

void tritonDemoteShapeControlRuns(const TritonScopePolicy& policy, NativeSlot* slots, int first, int last,
                                  const std::vector<kernelspec::RowDispatch>& dispatches,
                                  std::vector<std::string>& rejections, NDArray** outputSlots, int totalOutputSlots,
                                  NDArray** externalInputs, int numExternalInputs) {
  const auto admitted = [&](int s) {
    const size_t at = static_cast<size_t>(s - first);
    return rejections[at].empty() && dispatches[at].row != nullptr;
  };
  for (int s = first; s <= last;) {
    if (!admitted(s)) {
      ++s;
      continue;
    }
    const kernelspec::KernelCategory category = dispatches[static_cast<size_t>(s - first)].row->category;
    int end = s;
    while (end + 1 <= last && admitted(end + 1) &&
           dispatches[static_cast<size_t>(end + 1 - first)].row->category == category)
      ++end;

    // An explicit include must not be overridden by a heuristic.
    bool demote = policy.includedTypes.count(category) == 0;
    for (int n = s; demote && n <= end; ++n) {
      // A draw's output is generated values, never shape bookkeeping, whatever its
      // dtype or VALUE_DEPENDENT_SHAPE trait (its shape operand sizes the output).
      if (tritonStatefulProgramRow(dispatches[static_cast<size_t>(n - first)].row) ||
          dsp::hasNonLegacyMatmulArithmetic(slots[n]) ||
          tritonSlotLiftedByRoutingPolicy(slots[n], outputSlots, totalOutputSlots) ||
          !slotLooksLikeShapeControl(slots[n], outputSlots, totalOutputSlots, externalInputs, numExternalInputs))
        demote = false;
    }
    if (demote) {
      const std::string reason = std::string("section category ") + kernelspec::kernelCategoryName(category) +
                                 " is small-integer shape-control bookkeeping; it stays native (cheaper than compiled)";
      for (int n = s; n <= end; ++n) {
        rejections[static_cast<size_t>(n - first)] = reason;
        DSP_DIAG(COMPILE, "TritonCompileScope: slot %d '%s' %s", n, slots[n].ident.opName.c_str(), reason.c_str());
      }
    }
    s = end + 1;
  }
}

}  // namespace graph
}  // namespace sd

#endif  // SD_HAS_TRITON_COMPILE_SCOPE
