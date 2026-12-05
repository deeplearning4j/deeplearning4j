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
// Centralized analysis utilities for DSP infrastructure: cross-section
// intermediate detection and buffer alias detection.
//

#ifndef LIBND4J_DSP_ANALYSIS_UTILS_H
#define LIBND4J_DSP_ANALYSIS_UTILS_H

#include <ops/declarable/OpDescriptor.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/MatmulGemmFlags.h>
#include <graph/dispatch/MatmulGemmFlagsSlot.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <system/common.h>

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {
namespace dsp {

// A GEMM row's fourth integer argument selects its arithmetic: 0 legacy, 1
// SERIAL_FMA (generic/blas/matmul.cpp). A lowering that does not evaluate the
// serial FMA order supplies such a slot natively. The switch is read through
// the row's matmul contract (kernelspec::matmulGemmFlags), never off the raw
// iArgs and never from the op name: a GEMM-expansion row with its own argument
// convention keeps unrelated values there. tensormmul's iArgs are the
// variable-length contraction list "[axe0_size, axes_0..., axe1_size,
// axes_1...]" (a 2-axis-per-side contraction's iArgs[3] is 2), batched_gemm's
// are its transposes and dimensions, and a fixed GEMM's (vlm_vision_projection,
// column_parallel_linear, row_parallel_linear) are tp size, tp rank and
// gather-or-reduce at most. None of them has an arithmetic toggle.
SD_INLINE bool hasNonLegacyMatmulArithmetic(const NativeSlot& slot) {
  if (slot.args.numIArgs <= 3 || slot.args.iArgs == nullptr || slot.args.iArgs[3] == 0) return false;
  kernelspec::MatmulGemmFlags flags;
  return kernelspec::matmulGemmFlags(slot, flags) && flags.serialFma;
}

SD_INLINE bool hasNonLegacyMatmulArithmetic(NativeSlot* slots, int start, int end) {
  if (slots == nullptr || start < 0 || end < start) return false;
  for (int i = start; i <= end; ++i)
    if (hasNonLegacyMatmulArithmetic(slots[i])) return true;
  return false;
}

// A GEMM row's second float argument is matmul's beta: generic/blas/matmul.cpp
// computes z = alpha * (A @ B) + beta * z whenever beta is nonzero, reading
// the output buffer's prior contents as a real operand rather than only
// writing it. Eager execution always hands such an op a framework-allocated,
// zeroed output (ADR-0131), so beta effectively multiplies zero on every
// single eager call; DSP must reproduce that zeroing on every replay instead
// of treating the slot as fully-writing (which would let it accumulate across
// warmup/freeze/replay against stale or garbage buffer contents). `!= 0.0`
// deliberately also catches NaN/Inf beta: a non-finite beta must still read
// (and poison the result with) the output's prior contents exactly like
// native eager would, never silently get treated as a no-op. Beta is read
// through the row's matmul contract (kernelspec::matmulGemmFlags), never the
// op name: matmul_bp has no MATMUL row (it never reads pre-existing output,
// verified by trace), batched_gemm already self-zeroes its own output inside
// its op body before reading beta, and a fixed GEMM (vlm_vision_projection,
// column_parallel_linear, row_parallel_linear) is native mmul(A, B, C, 1, 0)
// that reads no float argument at all, so every one of them falls through
// this check whatever tArgs the call carries and keeps writing its whole
// output.
SD_INLINE bool matmulReadsOutputBuffer(const NativeSlot& slot) {
  if (slot.args.numTArgs <= 1 || slot.args.tArgs == nullptr || slot.args.tArgs[1] == 0.0) return false;
  kernelspec::MatmulGemmFlags flags;
  return kernelspec::matmulGemmFlags(slot, flags) && flags.beta != 0.0;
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

// The array a binding holds whenever a slot reading it runs, for compilation.
// A control-flow output can be dead when a segment is compiled: a Switch nulls
// its untaken output every iteration ("cf-switch-dead"), so a loop body's
// Switch input is null once the loop has exited -- the state precompilation
// after the warmup sees. Whenever the body runs, that output holds exactly the
// array its producer forwards, so compilation reads that array's shape, strides
// and dtype:
//   Switch (either output): data input 0 (input 1 is the predicate).
//   Merge:                  the first live alternative.
//   Enter, Exit, NextIteration, LoopCond: input 0.
//   identity ops:           the input feeding the same output index.
// Only the first numSlots slots are searched for producers. visitedSteps breaks
// the loop-carried Merge <- NextIteration <- ... <- Switch <- Merge cycle.
// Execution never reads this: it binds the live output slot, the same array.
SD_INLINE NDArray* resolveCompileViewArray(int binding, const NativeSlot* slots, int numSlots,
                                           NDArray** externalInputs, int numExternalInputs,
                                           NDArray** outputSlots, int totalOutputSlots) {
  auto live = [&](int b) -> NDArray* {
    if (b < 0) {
      const int ext = -(b + 1);
      return (externalInputs != nullptr && ext < numExternalInputs) ? externalInputs[ext] : nullptr;
    }
    return (outputSlots != nullptr && b < totalOutputSlots) ? outputSlots[b] : nullptr;
  };
  std::vector<int> pending(1, binding);
  std::vector<char> visitedSteps(static_cast<size_t>(slots != nullptr && numSlots > 0 ? numSlots : 0), 0);
  while (!pending.empty()) {
    const int b = pending.back();
    pending.pop_back();
    if (NDArray* array = live(b)) return array;
    // a missing external input has no producer to forward from
    const int producerStep = findProducingStepForOutputSlot(slots, numSlots, b);
    if (producerStep < 0) continue;
    const NativeSlot& producer = slots[producerStep];
    const int cfType = producer.cf.controlFlowType;
    if (cfType == CF_NONE && !producer.isIdentityOp()) continue;
    if (visitedSteps[static_cast<size_t>(producerStep)] != 0) continue;
    visitedSteps[static_cast<size_t>(producerStep)] = 1;
    if (cfType == CF_MERGE) {
      // pushed in reverse so the first alternative is followed first
      for (int i = producer.wiring.numInputs - 1; i >= 0; --i)
        pending.push_back(producer.wiring.inputSourceIndices[i]);
      continue;
    }
    int forwarded = 0;
    if (cfType == CF_NONE) {
      forwarded = -1;
      for (int o = 0; o < producer.wiring.numOutputs; ++o) {
        if (producer.wiring.outputSlotIndices[o] == b) {
          forwarded = o;
          break;
        }
      }
    }
    if (forwarded >= 0 && forwarded < producer.wiring.numInputs)
      pending.push_back(producer.wiring.inputSourceIndices[forwarded]);
  }
  return nullptr;
}

// outputSlots with every dead control-flow (or released identity) output
// replaced by resolveCompileViewArray's array; empty when no entry changes.
// A compiler reads it in place of the live table and never writes through it.
SD_INLINE std::vector<NDArray*> compileViewOutputSlots(const NativeSlot* slots, int numSlots,
                                                       NDArray** externalInputs, int numExternalInputs,
                                                       NDArray** outputSlots, int totalOutputSlots) {
  std::vector<NDArray*> view;
  if (slots == nullptr || outputSlots == nullptr) return view;
  for (int s = 0; s < numSlots; ++s) {
    const NativeSlot& slot = slots[s];
    if (slot.cf.controlFlowType == CF_NONE && !slot.isIdentityOp()) continue;
    for (int o = 0; o < slot.wiring.numOutputs; ++o) {
      const int index = slot.wiring.outputSlotIndices[o];
      if (index < 0 || index >= totalOutputSlots || outputSlots[index] != nullptr) continue;
      NDArray* forwarded = resolveCompileViewArray(index, slots, numSlots, externalInputs, numExternalInputs,
                                                   outputSlots, totalOutputSlots);
      if (forwarded == nullptr) continue;
      if (view.empty()) view.assign(outputSlots, outputSlots + totalOutputSlots);
      view[static_cast<size_t>(index)] = forwarded;
    }
  }
  return view;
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

// ADR-0144: a data-dependent-extent range a lane admitted is never platform-captured
// (platformShouldUseGraph returns false; executeSegmentWithGpuGraph throws), and dispatchSegment
// invokes the lane's compiled artifact directly on every call. Once the lane has compiled it
// (identity published), its lifecycle stays in CAPTURING: that is the steady state of an artifact
// that never seals. Replay-mode reporting, plan-phase promotion and the steady-state count all read
// this one definition. A promotion gate that waits for a replay graph here waits for something
// dispatch forbids, and the strict modes then raise a DSP MODE VIOLATION.
SD_INLINE bool segmentIsDataDependentExtentDirectSteadyState(const GraphSegment& seg) {
  return seg.def.selectedBackend == SelectedBackend::GRAPH_BACKEND && seg.def.isCapturable &&
         seg.def.rangeHasDataDependentExtent && seg.resolvedGraphBackend != nullptr &&
         !seg.exec.compiledByBackend.empty() &&
         (seg.exec.segPhase.needsCapture() || seg.exec.segPhase.isSealed());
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

// A value-dependent slot whose declared shape-value input is an external
// placeholder takes its output extent from a per-call user value (concat's axis,
// a reshape target fed by the caller). Nothing produced inside the plan
// announces that value changing, so the extent is not replay-stable: the slot,
// its consumers and its segment must re-prove shapes on every execution.
// Only an explicit declaration counts: the conservative answer for an undeclared
// op would also claim payload placeholders and take their slots out of replay.
SD_INLINE bool isExternalShapeControlInput(const NativeSlot& slot, int input) {
  if (!slot.flags.outputShapeDependsOnInputValues || slot.ident.op == nullptr) return false;
  if (input < 0 || input >= slot.wiring.numInputs) return false;
  if (slot.wiring.inputSourceIndices[input] >= 0 ||
      slot.wiring.inputSourceTypes[input] != SOURCE_PLACEHOLDER) {
    return false;
  }
  const auto* descriptor = slot.ident.op->getOpDescriptor();
  return descriptor->declaresShapeValueInputs() &&
         descriptor->usesInputValuesForShape(input, slot.wiring.numInputs, slot.args.numIArgs,
                                             slot.args.bArgs, slot.args.numBArgs);
}

// A tiny integral/BOOL tensor: the form a reshape target, slice bound or axis takes.
// Shape functions read such tensors on the host, so DSP drains their producers and
// keys plans by their values. OpDescriptor owns the predicate (shared with the
// SameDiff shape caches through opInputIsShapeValueControl).
SD_INLINE bool isSmallIntegralControlArray(NDArray* arr) {
  return arr != nullptr && sd::ops::OpDescriptor::isSmallIntegralControl(arr->dataType(), arr->lengthOf());
}

// Whether input `i` of a value-dependent slot is one its shape function reads; see
// OpDescriptor::isShapeValueControlInput, which answers from the op's own
// declaration only. An op-less slot is a control-flow router (Switch/Merge/Enter/
// Exit/NextIteration/LoopCond, NativePlanCompiler.cpp): it selects or forwards a
// whole input and never sizes an output from a value, so none of its inputs is one.
SD_INLINE bool isShapeValueControlInput(const NativeSlot& slot, int i, NDArray* arr) {
  if (arr == nullptr) return false;
  if (slot.ident.op == nullptr) return false;
  return slot.ident.op->getOpDescriptor()->isShapeValueControlInput(
      i, slot.wiring.numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs, arr->dataType(),
      arr->lengthOf());
}

SD_INLINE bool slotHasExternalShapeControl(const NativeSlot& slot) {
  for (int i = 0; i < slot.wiring.numInputs; i++) {
    if (isExternalShapeControlInput(slot, i)) return true;
  }
  return false;
}

// True when a slot of [startSlot, endSlot] has no output array yet. Nothing
// has recorded that slot's output extent, so central admission has none to
// describe; a data-dependent output is in that state until an execution
// produces it (ADR-0144).
SD_INLINE bool rangeAwaitsRecordedExtents(const NativeSlot* slots, NDArray* const* outputSlots,
                                          int totalOutputSlots, int startSlot, int endSlot) {
  for (int s = startSlot; s <= endSlot; ++s) {
    for (int o = 0; o < slots[s].wiring.numOutputs; ++o) {
      const int outputSlot = slots[s].wiring.outputSlotIndices[o];
      if (outputSlot >= 0 && outputSlot < totalOutputSlots && outputSlots[outputSlot] == nullptr) return true;
    }
  }
  return false;
}

// The first slot in [startSlot, endSlot] whose output shape is decided by a
// shape-value control CONSUMED from a step inside that same range, or -1.
//
// Such a range cannot be sealed: its consumer needs a value its own segment has
// not produced yet, so no compiled/captured lane can supply it. Segmentation asks
// this BEFORE sealing (NativeDynamicShapePlan::buildSegments) so the range is split
// at the producer instead of being built and then failed at execution -- the same
// contract findIntraSegmentShapeControlProducer enforces at admission time
// (NativeDynamicShapePlan_segments.cpp), evaluated from wiring only: no values, no
// arrays, no device reads, so it is safe and free on every call.
//
// A wired input names a SOURCE index, not a slot: the producer slot is the one
// whose outputSlotIndices contains it. Comparing the source index against slot
// numbers directly never matches, which is why this must mirror the admission-side
// detector's own output-slot lookup rather than assume the two are the same space.

SD_INLINE bool segmentHasExternalShapeControl(const GraphSegment& seg, const NativeSlot* slots,
                                              int numSlots) {
  if (slots == nullptr) return false;
  for (int step = seg.def.startSlot; step <= seg.def.endSlot && step < numSlots; step++) {
    if (slotHasExternalShapeControl(slots[step])) return true;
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
// point iteration is required. computeTaintedSlotClosure is that pass for any
// seed; the dynamic-output-size and external-shape-control closures below
// differ only in their seed.
template <typename SeedPredicate>
std::vector<bool> computeTaintedSlotClosure(const NativeSlot* slots, int numSlots, int totalOutputSlots,
                                            SeedPredicate isSeed) {
  std::vector<bool> tainted(numSlots > 0 ? numSlots : 0, false);
  if (slots == nullptr || numSlots <= 0 || totalOutputSlots <= 0) return tainted;

  std::vector<bool> taintedOutputSlot(totalOutputSlots, false);
  for (int s = 0; s < numSlots; s++) {
    if (isSeed(slots[s])) {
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

SD_INLINE std::vector<bool> computeDynamicOutputSizeTaintedSlots(
    const NativeSlot* slots, int numSlots, int totalOutputSlots) {
  return computeTaintedSlotClosure(slots, numSlots, totalOutputSlots,
                                   [](const NativeSlot& slot) { return slot.hasDynamicOutputSize(); });
}

// Slots whose extent follows an external shape control (slotHasExternalShapeControl)
// and every consumer of them. Unlike a dynamic-output-size producer the extent is
// known on the host before the op runs, so these slots stay capturable: their
// segment re-keys on the control's value (computeSegmentShapeKey) instead of
// leaving the replay range. Plan construction seeds isDynamicShape from it so the
// frozen fast paths re-prove these slots every execution.
SD_INLINE std::vector<bool> computeExternalShapeControlTaintedSlots(
    const NativeSlot* slots, int numSlots, int totalOutputSlots) {
  return computeTaintedSlotClosure(slots, numSlots, totalOutputSlots,
                                   [](const NativeSlot& slot) { return slotHasExternalShapeControl(slot); });
}

// Computes, per internal output slot index in [0, totalOutputSlots), whether its runtime
// VALUES can change between two calls of a plan with identical external input shapes.
//
// An output slot is shape-invariant (0 = NOT live) iff it is produced by a pure op whose inputs
// are only graph constants (SOURCE_CONSTANT), untainted value-independent shape readers
// (shape_of / size_at / rank -- NativeSlot::isValueIndependentShapeOutput()), or earlier proven
// shape-invariant internal outputs (e.g. shape_of -> gather -> stack -> reshape). Every other
// output slot (anything reachable from a SOURCE_PLACEHOLDER / SOURCE_VARIABLE data value, a
// stateful/host-readback/data-dependent/dynamic-output-size/control-flow op, or an unvisited
// back-edge) is conservatively marked LIVE (1).
SD_INLINE std::vector<uint8_t> computeLiveValueOutputSlots(
    const NativeSlot* slots, int numSlots, int totalOutputSlots) {
  std::vector<uint8_t> live(totalOutputSlots > 0 ? static_cast<size_t>(totalOutputSlots) : 0, 1);
  if (slots == nullptr || numSlots <= 0 || totalOutputSlots <= 0) return live;

  const std::vector<bool> dynamicOutputSizeTainted =
      computeDynamicOutputSizeTaintedSlots(slots, numSlots, totalOutputSlots);
  const std::vector<bool> externalControlTainted =
      computeExternalShapeControlTaintedSlots(slots, numSlots, totalOutputSlots);

  for (int s = 0; s < numSlots; ++s) {
    const NativeSlot& slot = slots[s];
    bool slotLive = false;
    if (slot.cf.controlFlowType != CF_NONE ||
        slot.hasDynamicOutputSize() ||
        slot.hasOpTrait(sd::ops::OP_TRAIT_STATEFUL) ||
        slot.hasOpTrait(sd::ops::OP_TRAIT_HOST_READBACK) ||
        slot.hasOpTrait(sd::ops::OP_TRAIT_DATA_DEPENDENT)) {
      slotLive = true;
    } else if (slot.isValueIndependentShapeOutput() && !slot.flags.outputShapeDependsOnInputValues) {
      // shape_of / size_at / rank: output values depend ONLY on input shapes.
      // Invariant for fixed external shapes unless the input's own shape is value-dependent.
      slotLive = dynamicOutputSizeTainted[s] || externalControlTainted[s];
    } else {
      for (int k = 0; k < slot.wiring.numInputs; ++k) {
        if (slot.wiring.inputSourceIndices == nullptr) {
          slotLive = true;
          break;
        }
        const int src = slot.wiring.inputSourceIndices[k];
        if (src >= 0) {
          if (src >= totalOutputSlots || live[src] != 0) {
            slotLive = true;
            break;
          }
        } else {
          // Only SOURCE_CONSTANT is guaranteed value-invariant across calls.
          if (slot.wiring.inputSourceTypes == nullptr ||
              slot.wiring.inputSourceTypes[k] != SOURCE_CONSTANT) {
            slotLive = true;
            break;
          }
        }
      }
    }
    if (!slotLive && slot.wiring.outputSlotIndices != nullptr) {
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        const int outIdx = slot.wiring.outputSlotIndices[o];
        if (outIdx >= 0 && outIdx < totalOutputSlots) live[outIdx] = 0;
      }
    }
  }
  return live;
}

// The first slot in [startSlot, endSlot] whose declared shape-value control operand (e.g. repeat's
// tensor `counts`, range's start/limit when the op reads their values for its output shape) is
// produced by an op INSIDE the same range AND whose value is LIVE (can vary across calls with
// identical external input shapes). Shape-and-constant-only chains (e.g. shape_of -> gather ->
// stack -> reshape) are invariant for the plan's external input shapes and materialized by the
// shape pre-pass / frozen-constant detector, so they do NOT split a segment.
//
// Metadata-only: reads op descriptors and wiring, never arrays or device values, so it is safe to
// evaluate during buildSegments() on every call. buildSegments() uses this as a hard boundary
// (shapeControlBoundary); executeSegmentWithGraphBackend() re-checks it as defense in depth for
// plans whose segments were formed before the producer resolved (its late detection must not hit
// an already-sealed segment, which is why the build-time split exists).
// Returns the consumer slot index, or -1 when the range is clean. consumerInput/producerStep, when
// non-null, receive the offending input ordinal and the producing step for diagnostics.
SD_INLINE int firstIntraRangeShapeControlConsumer(
    const NativeSlot* slots, int startSlot, int endSlot,
    int* consumerInput, int* producerStep,
    const std::vector<uint8_t>* liveValueOutputs = nullptr) {
  if (slots == nullptr) return -1;
  int unusedInput = -1;
  int unusedProducer = -1;
  int* inputOut = consumerInput != nullptr ? consumerInput : &unusedInput;
  int* producerOut = producerStep != nullptr ? producerStep : &unusedProducer;
  for (int s = startSlot; s <= endSlot; ++s) {
    const NativeSlot& slot = slots[s];
    if (!slot.flags.outputShapeDependsOnInputValues) continue;
    if (slot.ident.op == nullptr) continue;
    const auto* descriptor = slot.ident.op->getOpDescriptor();
    if (descriptor == nullptr || !descriptor->declaresShapeValueInputs()) continue;
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      if (slot.wiring.inputSourceIndices == nullptr) break;
      if (!descriptor->usesInputValuesForShape(i, slot.wiring.numInputs, slot.args.numIArgs,
                                               slot.args.bArgs, slot.args.numBArgs))
        continue;
      const int srcIdx = slot.wiring.inputSourceIndices[i];
      // An external input (negative source index) is produced outside the graph,
      // so it can never be an intra-range control.
      if (srcIdx < 0) continue;
      // Shape-and-constant-only controls (e.g. shape_of -> gather -> stack -> reshape)
      // depend solely on external input shapes and constants; they are invariant for the
      // plan's shape key and never need to split the segment.
      if (liveValueOutputs != nullptr &&
          srcIdx < static_cast<int>(liveValueOutputs->size()) &&
          (*liveValueOutputs)[srcIdx] == 0) {
        continue;
      }
      for (int p = startSlot; p <= endSlot; ++p) {
        if (slots[p].wiring.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < slots[p].wiring.numOutputs; ++o) {
          if (slots[p].wiring.outputSlotIndices[o] != srcIdx) continue;
          *inputOut = i;
          *producerOut = p;
          return s;
        }
      }
    }
  }
  return -1;
}

}  // namespace dsp
}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_DSP_ANALYSIS_UTILS_H
