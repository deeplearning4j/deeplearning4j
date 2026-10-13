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
// Centralized analysis utilities for DSP infrastructure.
// Replaces ad-hoc cross-section intermediate detection and buffer alias
// detection that was duplicated across TritonIRBuilder_module.cpp.
//

#ifndef LIBND4J_DSP_ANALYSIS_UTILS_H
#define LIBND4J_DSP_ANALYSIS_UTILS_H

#include <ops/declarable/OpDescriptor.h>
#include <graph/NativeDynamicShapePlan.h>
#include <system/common.h>

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {
namespace dsp {

// Dense matmul's fourth integer argument is arithmetic, not a backend hint.
// Until a lowering implements SERIAL_FMA it must reject this ABI before admission.
SD_INLINE bool hasNonLegacyMatmulArithmetic(const NativeSlot& slot) {
  const auto& name = slot.ident.opName;
  return slot.args.numIArgs > 3 && slot.args.iArgs[3] != 0 &&
      (name == "matmul" || name == "mmul" || name == "mMul" ||
       name == "gemm" || name == "gemv" || name == "dot");
}

SD_INLINE bool hasNonLegacyMatmulArithmetic(NativeSlot* slots, int start, int end) {
  if (slots == nullptr || start < 0 || end < start) return false;
  for (int i = start; i <= end; ++i)
    if (hasNonLegacyMatmulArithmetic(slots[i])) return true;
  return false;
}

// ─── Cross-section intermediate detection ────────────────────────────────────
//
// A cross-section intermediate is a slot output that is:
//   1. Produced in one KernelSection
//   2. Consumed in a DIFFERENT KernelSection within the same kernel
//
// These require global-memory buffers because values cannot be forwarded
// through SSA registers across section boundaries.

template <typename SectionT>
SD_INLINE std::unordered_set<int> identifyCrossSectionIntermediates(
    NativeSlot* slots, int startSlot, int endSlot,
    const std::vector<SectionT>& sections) {

  // Build set of all slot outputs produced within the kernel range
  std::unordered_set<int> internalOutputs;
  for (int s = startSlot; s <= endSlot; s++) {
    for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
      internalOutputs.insert(slots[s].wiring.outputSlotIndices[o]);
    }
  }

  std::unordered_set<int> result;
  for (size_t si = 0; si < sections.size(); si++) {
    auto& sec = sections[si];
    for (int i = sec.startSlot; i <= sec.endSlot; i++) {
      for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
        int srcIdx = slots[i].wiring.inputSourceIndices[inp];
        if (srcIdx < 0) continue;  // External input

        // Check if produced in a DIFFERENT section
        bool producedInThisSection = false;
        for (int j = sec.startSlot; j <= sec.endSlot; j++) {
          for (int o = 0; o < slots[j].wiring.numOutputs; o++) {
            if (slots[j].wiring.outputSlotIndices[o] == srcIdx) {
              producedInThisSection = true;
              break;
            }
          }
          if (producedInThisSection) break;
        }
        if (!producedInThisSection && internalOutputs.count(srcIdx)) {
          result.insert(srcIdx);
        }
      }
    }
  }
  return result;
}

// ─── Producer section lookup ─────────────────────────────────────────────────
//
// Maps each internal slot output to the section index that produces it.

template <typename SectionT>
SD_INLINE std::unordered_map<int, int> buildProducerSectionMap(
    NativeSlot* slots,
    const std::vector<SectionT>& sections,
    const std::unordered_set<int>& internalOutputs) {

  std::unordered_map<int, int> result;
  for (size_t secIdx = 0; secIdx < sections.size(); secIdx++) {
    for (int si = sections[secIdx].startSlot; si <= sections[secIdx].endSlot; si++) {
      for (int o = 0; o < slots[si].wiring.numOutputs; o++) {
        int outIdx = slots[si].wiring.outputSlotIndices[o];
        if (internalOutputs.count(outIdx)) {
          result[outIdx] = static_cast<int>(secIdx);
        }
      }
    }
  }
  return result;
}

// ─── Buffer alias detection ──────────────────────────────────────────────────
//
// Builds a set of GPU buffer addresses from input args. Used to detect when
// an output slot shares the same GPU buffer as an input (view aliasing).
// Storing to an aliased output creates a data race — different warps may
// execute the store before other warps read the aliased input.

// Analysis must not call NDArray::specialBuffer(): it can migrate storage to
// the compiler worker's device and invalidate addresses owned by a live plan.
// Match specialBuffer's view-relative address without allocation or transfer.
SD_INLINE void* existingSpecialBuffer(NDArray* array) {
  auto* buffer = array != nullptr ? array->dataBuffer() : nullptr;
  void* base = buffer != nullptr ? buffer->special() : nullptr;
  return base != nullptr
      ? static_cast<void*>(static_cast<int8_t*>(base) + array->offset() * array->sizeOfT())
      : nullptr;
}

template <typename ArgT>
SD_INLINE std::unordered_set<uintptr_t> buildInputBufferAddressSet(
    const std::vector<ArgT>& inputArgs,
    NDArray** outputSlots, int totalOutputSlots,
    NDArray** externalInputs, int numExternalInputs) {

  std::unordered_set<uintptr_t> result;
  for (auto& inArg : inputArgs) {
    NDArray* inArr = nullptr;
    if (inArg.slotIndex < 0) {
      int ei = -(inArg.slotIndex + 1);
      if (ei < numExternalInputs && externalInputs[ei]) inArr = externalInputs[ei];
    } else {
      if (inArg.slotIndex < totalOutputSlots && outputSlots && outputSlots[inArg.slotIndex])
        inArr = outputSlots[inArg.slotIndex];
    }
    if (void* address = existingSpecialBuffer(inArr)) {
      result.insert(reinterpret_cast<uintptr_t>(address));
    }
  }
  return result;
}

// Check if a specific output slot's buffer aliases any input buffer.
SD_INLINE bool isOutputAliasedWithInput(
    int outSlotIdx,
    NDArray** outputSlots, int totalOutputSlots,
    const std::unordered_set<uintptr_t>& inputBufferAddrs) {

  if (!outputSlots || outSlotIdx < 0 || outSlotIdx >= totalOutputSlots) return false;
  NDArray* outArr = outputSlots[outSlotIdx];
  void* address = existingSpecialBuffer(outArr);
  if (address == nullptr) return false;
  uintptr_t outAddr = reinterpret_cast<uintptr_t>(address);
  return inputBufferAddrs.count(outAddr) > 0;
}

// ─── Slot trait resolution ───────────────────────────────────────────────────
//
// Resolves the combined op traits for a slot from both the op descriptor
// and the slot's cached flags. Centralizes the manual bit-setting pattern
// that was duplicated in TritonGraphBackend_compile.cu.

SD_INLINE uint64_t resolveSlotTraits(const NativeSlot& slot) {
  return slot.opTraits();
}

// ─── Slot/segment producer lookup ───────────────────────────────────────────
//
// Find which step in a segment range produces a given output slot index.
// Returns -1 if no producer found within the segment.

SD_INLINE int findProducerStepInSegment(const GraphSegment& seg, const NativeSlot* slots, int outputSlotIdx) {
  if (slots == nullptr || outputSlotIdx < 0) return -1;
  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    const auto& slot = slots[s];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      if (slot.wiring.outputSlotIndices[o] == outputSlotIdx) {
        return s;
      }
    }
  }
  return -1;
}

// Find which step across ALL slots produces a given output slot index.
// Returns -1 if no producer found.

SD_INLINE int findProducingStepForOutputSlot(const NativeSlot* slots, int numSlots, int outputSlotIdx) {
  if (slots == nullptr || outputSlotIdx < 0) return -1;
  for (int s = 0; s < numSlots; s++) {
    const auto& slot = slots[s];
    for (int o = 0; o < slot.wiring.numOutputs; o++) {
      if (slot.wiring.outputSlotIndices[o] == outputSlotIdx) {
        return s;
      }
    }
  }
  return -1;
}

// A direct-compiled GraphBackend artifact (e.g. OneDnn/OpenVino on CPU) is a
// backend-owned compiled artifact that is bound and invoked on every call,
// rather than a platform replay handle (CUDA graphs, Triton). It reaches a
// sealed steady state the same way a replay-handle backend does; this check
// mirrors SegmentLifecycle::markDirectGraphBackendCompiled's publication
// contract so every caller agrees on what "ready" means for this artifact
// kind.
SD_INLINE bool segmentHasReadyDirectArtifact(const GraphSegment& seg) {
  return seg.exec.outcome == SegmentExecOutcome::DIRECT_COMPILED &&
         seg.exec.segPhase.isSealed() &&
         seg.resolvedGraphBackend != nullptr &&
         seg.resolvedGraphBackendPolicy.artifactKind ==
             GraphBackendArtifactKind::DIRECT_COMPILED &&
         seg.compiledGraphBackendArtifactOwner == seg.resolvedGraphBackend &&
         seg.compiledGraphBackendArtifact &&
         seg.compiledGraphBackendArtifactShapeKey ==
             seg.def.shapeKeyState.compiledShapeKey;
}

// Check if a segment has internal inputs to value-dependent-shape ops.
// This determines whether replay invariant tracking is needed.

SD_INLINE bool segmentHasInternalValueShapeInputs(const GraphSegment& seg, const NativeSlot* slots) {
  if (slots == nullptr) return false;

  for (int s = seg.def.startSlot; s <= seg.def.endSlot; s++) {
    const uint64_t traits = resolveSlotTraits(slots[s]);
    if ((traits & sd::ops::OP_TRAIT_VALUE_DEPENDENT_SHAPE) == 0) continue;

    for (int i = 0; i < slots[s].wiring.numInputs; i++) {
      const int srcIdx = slots[s].wiring.inputSourceIndices[i];
      if (srcIdx < 0) continue;
      if (findProducerStepInSegment(seg, slots, srcIdx) >= 0) {
        return true;
      }
    }
  }

  return false;
}

// Check whether a segment consumes an output produced outside its own range
// whose extent may change at runtime. This is distinct from an internal
// value-dependent control: the boundary tensor's current shape must participate
// in the segment cache key before any compiled artifact can be replayed.
SD_INLINE bool segmentHasDynamicCrossSegmentInput(
    const GraphSegment& seg, const NativeSlot* slots, int numSlots) {
  if (slots == nullptr || numSlots <= 0) return false;

  std::unordered_set<int> internalOutputs;
  for (int step = seg.def.startSlot; step <= seg.def.endSlot && step < numSlots; step++) {
    for (int output = 0; output < slots[step].wiring.numOutputs; output++) {
      internalOutputs.insert(slots[step].wiring.outputSlotIndices[output]);
    }
  }

  for (int step = seg.def.startSlot; step <= seg.def.endSlot && step < numSlots; step++) {
    for (int input = 0; input < slots[step].wiring.numInputs; input++) {
      const int sourceSlot = slots[step].wiring.inputSourceIndices[input];
      if (sourceSlot < 0 || internalOutputs.count(sourceSlot) != 0) continue;

      const int producerStep = findProducingStepForOutputSlot(slots, numSlots, sourceSlot);
      if (producerStep < 0 || producerStep >= numSlots ||
          (producerStep >= seg.def.startSlot && producerStep <= seg.def.endSlot)) {
        continue;
      }
      const auto& producer = slots[producerStep];
      if (producer.flags.isDynamicShape || producer.hasDynamicOutputSize() ||
          producer.flags.outputShapeDependsOnInputValues) {
        return true;
      }
    }
  }
  return false;
}

// Resolve an input source index to the corresponding NDArray.
// Positive indices are output slot references; negative indices encode
// external inputs as -(extIdx+1).

SD_INLINE NDArray* resolveInputSourceArray(int srcIdx,
                                           NDArray** outputSlots, int totalOutputSlots,
                                           NDArray** externalArrays, int numExt) {
  if (srcIdx < 0) {
    const int extIdx = -(srcIdx + 1);
    return (extIdx >= 0 && extIdx < numExt) ? externalArrays[extIdx] : nullptr;
  }
  return (srcIdx >= 0 && srcIdx < totalOutputSlots) ? outputSlots[srcIdx] : nullptr;
}

// ─── Dynamic-output-size transitive closure ──────────────────────────────────
//
// A slot is "dynamic-output-size-tainted" when it IS a dynamic-output-size
// producer (NonMaxSuppression, single-arg Where, Unique, NonZero — see
// NativeSlot::hasDynamicOutputSize()) or consumes, directly or transitively,
// the output of one. Such a slot has a runtime-varying shape even when the
// op itself carries no such trait of its own (e.g. gather/reduce_sum/size
// reading a NonMaxSuppression kept-box count) and can never be a member of a
// monolithic replaying range (CUDA graph / Triton / Vulkan recorder) that
// bakes shapes at capture/compile time: a later execution with a different
// upstream count would replay a kernel compiled for the wrong shape and
// silently produce wrong values.
//
// Deliberately narrower than, and computed independently of, the persistent
// flags.isDynamicShape field on NativeSlot: that field is seeded the same
// way (hasDynamicOutputSize()) but ALSO gets promoted by shape drift observed
// during phaseWarmup/REPLAYING (e.g. KV-cache slices with a genuinely
// variable sequence length) and is consulted by the REPLAYING ultra-fast
// path (NativeDynamicShapePlan_gpubackend.cu) to decide whether a slot's own
// extent needs re-proving — not whether the slot may be captured. Reusing it
// for capturability would pull already-working KV-cache capture paths out of
// their capturable segments. This closure intentionally does not read or
// write flags.isDynamicShape and mutates no slot state; it is a pure,
// idempotent function of the static op-wiring graph alone, safe to recompute
// on demand. It is shared between buildSegments() (segmentation-level
// capture-range exclusion, backend-generic — see NativeDynamicShapePlan.cpp)
// and detectFrozenConstants() (freeze-eligibility — see
// NativeDynamicShapePlan_slotexec.cpp) so the propagation lives in exactly
// one place instead of being duplicated across both call sites.
//
// Slots are assumed topologically ordered by construction (producer index <
// consumer index), matching every other single-forward-pass propagation in
// this codebase, so one pass over 0..numSlots-1 is sufficient — no fixed-
// point iteration is required.
SD_INLINE std::vector<bool> computeDynamicOutputSizeTaintedSlots(
    const NativeSlot* slots, int numSlots, int totalOutputSlots) {
  std::vector<bool> tainted(numSlots > 0 ? numSlots : 0, false);
  if (slots == nullptr || numSlots <= 0 || totalOutputSlots <= 0) return tainted;

  std::vector<bool> taintedOutputSlot(totalOutputSlots, false);
  for (int s = 0; s < numSlots; s++) {
    if (slots[s].hasDynamicOutputSize()) {
      tainted[s] = true;
      for (int o = 0; o < slots[s].wiring.numOutputs; o++) {
        int oi = slots[s].wiring.outputSlotIndices[o];
        if (oi >= 0 && oi < totalOutputSlots) taintedOutputSlot[oi] = true;
      }
    }
  }

  for (int s = 0; s < numSlots; s++) {
    if (tainted[s]) continue;
    const auto& sl = slots[s];
    bool inputTainted = false;
    for (int i = 0; i < sl.wiring.numInputs; i++) {
      int src = sl.wiring.inputSourceIndices[i];
      if (src >= 0 && src < totalOutputSlots && taintedOutputSlot[src]) {
        inputTainted = true;
        break;
      }
    }
    if (!inputTainted) continue;
    tainted[s] = true;
    for (int o = 0; o < sl.wiring.numOutputs; o++) {
      int oi = sl.wiring.outputSlotIndices[o];
      if (oi >= 0 && oi < totalOutputSlots) taintedOutputSlot[oi] = true;
    }
  }

  return tainted;
}

}  // namespace dsp
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_DSP_ANALYSIS_UTILS_H
