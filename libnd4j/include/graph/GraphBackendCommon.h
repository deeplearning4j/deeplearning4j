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
// Shared types and utilities for all graph backends (CPU and GPU).
//
// Extracts common definitions that were duplicated across 6+ backend headers:
//   - SegmentCacheKey / SegmentCacheHash: cache key for compiled segments
//   - ArgMapping: maps kernel buffer arguments to slot/external indices
//   - buildArgMappings(): reconstructs the 3-phase arg ordering used by
//     MLIR-based backends (CpuIRBuilder, MlxIRBuilder, ArmHybrid)
//

#ifndef LIBND4J_GRAPH_BACKEND_COMMON_H
#define LIBND4J_GRAPH_BACKEND_COMMON_H

#include <graph/NativeDynamicShapePlan.h>
#include <graph/DspDiagnostics.h>
#include <graph/dispatch/SegmentEmissionIdentity.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <system/common.h>
#include <system/config/DispatchEpoch.h>

#include <cstdint>
#include <functional>
#include <unordered_set>
#include <vector>

namespace sd {
namespace graph {

// ─── Plan source resolution ───────────────────────────────────────────────────
//
// Resolve one wiring/plan source index to its NDArray*, using the same sign
// convention as kernelspec::SlotOperand::id (RowDispatch.h): >= 0 names a
// producing slot's flat output index (index into `outputSlots`); < 0 names an
// external input, decoded as -(sourceIndex + 1) (index into `externalInputs`).
// This exact branch was duplicated as a locally-named helper in at least
// StableHloGraphLowering.cpp (`arrayForSource`), NnapiGraphBackend.cpp
// (`resolveSourceArray`), and OneDnnGraphBackend.cpp (`resolveWiringArray` /
// `resolveArray`), plus inline at every one of buildArgMappings' three phases
// below and at several more backend call sites -- one bounds-checked
// resolution, not N copies that could individually drift on the bounds check.
inline NDArray* planSourceArray(int sourceIndex, NDArray** externalInputs, int numExternalInputs,
                                NDArray** outputSlots, int totalOutputSlots) {
  if (sourceIndex < 0) {
    const int externalIndex = -(sourceIndex + 1);
    return externalInputs != nullptr && externalIndex >= 0 && externalIndex < numExternalInputs
               ? externalInputs[externalIndex]
               : nullptr;
  }
  return outputSlots != nullptr && sourceIndex >= 0 && sourceIndex < totalOutputSlots
             ? outputSlots[sourceIndex]
             : nullptr;
}

// ─── Segment cache key (used by all 6 CPU backends + GPU JIT backends) ───────
//
// A lane whose segment-internal (produced-and-consumed-only-inside-the-range)
// arrays can vary dtype at a fixed (startSlot, endSlot, shapeKey) -- e.g. a
// FLOAT32 vs INT8 intermediate under the same external shapes -- MUST populate
// segInternalDtypeHash via computeSegInternalDtypeHash() below; otherwise two
// such segments collide on one cache entry and a swapped-dtype kernel/buffer
// interpretation follows (see TritonGraphBackend.h's own segInternalDtypeHash
// field, added for exactly this reason, and HexagonGraphBackend.h which
// lacked it).
//
// ADR-0168 DispatchEpoch: dispatchFingerprint is the fingerprint of the
// mutable routing inputs (routing policy, numerics permissions, helper config,
// Triton compile scope) the segment is compiled under. The only constructor
// takes every other field and reads the fingerprint itself, so a call site
// cannot leave it out: the old aggregate form `{start, end, shapeKey}` no
// longer compiles. There is no default constructor.
struct SegmentCacheKey {
  int startSlot;
  int endSlot;
  LongType shapeKey;
  size_t segInternalDtypeHash;
  uint64_t dispatchFingerprint;
  SegmentCacheKey(int start, int end, LongType shape, size_t segDtypeHash)
      : startSlot(start),
        endSlot(end),
        shapeKey(shape),
        segInternalDtypeHash(segDtypeHash),
        dispatchFingerprint(config::DispatchEpoch::getInstance().fingerprint()) {}
  bool operator==(const SegmentCacheKey& o) const {
    return startSlot == o.startSlot && endSlot == o.endSlot && shapeKey == o.shapeKey &&
           segInternalDtypeHash == o.segInternalDtypeHash && dispatchFingerprint == o.dispatchFingerprint;
  }
};

struct SegmentCacheHash {
  size_t operator()(const SegmentCacheKey& k) const {
    size_t h = std::hash<int>()(k.startSlot);
    h ^= std::hash<int>()(k.endSlot) << 1;
    h ^= std::hash<LongType>()(k.shapeKey) << 2;
    h ^= std::hash<size_t>()(k.segInternalDtypeHash) << 3;
    h ^= std::hash<uint64_t>()(k.dispatchFingerprint) << 4;
    return h;
  }
};

// This header once declared a narrower, unreachable free-function
// computeSegInternalDtypeHash() of its own and was deleted for exactly that
// reason (no caller reached it). TritonGraphBackend::computeSegInternalDtypeHash
// (TritonGraphBackend.cpp) and TritonCpuGraphBackend::computeSegInternalDtypeHash
// (TritonCpuGraphBackend.cpp) are not that function: both are a one-line cast
// around kernelspec::segmentEmissionIdentity() (SegmentEmissionIdentity.h --
// the identity Triton GPU, Triton CPU and Hexagon already share for their
// SegmentCacheKey.segInternalDtypeHash field), and the two class-static
// methods had drifted into being byte-identical bodies. This is that one
// shared definition; both backends' static methods now forward to it instead
// of each inlining the same cast separately.
inline size_t computeSegInternalDtypeHash(NativeSlot* slots, int startSlot, int endSlot, NDArray** externalInputs,
                                           int numExternalInputs, NDArray** outputSlots, int totalOutputSlots) {
  return static_cast<size_t>(kernelspec::segmentEmissionIdentity(slots, startSlot, endSlot, externalInputs,
                                                                 numExternalInputs, outputSlots, totalOutputSlots));
}

// ─── Argument mapping (used by MLIR-based backends: MLIR CPU, ARM Hybrid, MLX) ──

struct ArgMapping {
  int sourceIndex;  // <0: external input (-(idx+1)), >=0: outputSlot index
  bool isOutput;
};

// ─── Backend-neutral output materialization analysis ──────────────────────────

/**
 * Compute the slot outputs that a compiled graph range must materialize.
 *
 * An output is visible when it is consumed outside [startSlot, endSlot], was
 * explicitly requested by the caller, or is terminal (not consumed by any
 * slot) and not elided. Outputs consumed only inside the range stay
 * backend-local. An elided output (ADR-0141, kernelspec::liveSlotOutputElided
 * over the slot's bound input arrays, asserted against the output's own array)
 * has no consumer and no requester by construction and no lane writes it, so it
 * never crosses a boundary. This is a NativeSlot dataflow operation shared by
 * every compiled backend; backend-specific operand/node construction happens
 * only after this decision.
 */
inline std::unordered_set<int> computeExternallyVisibleOutputSlots(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    const int* requestedOutputSlotIndices = nullptr,
    int numRequestedOutputs = 0) {
  std::unordered_set<int> segmentOutputs;
  std::unordered_set<int> externallyVisible;
  std::unordered_set<int> consumedAnywhere;

  if (slots == nullptr || startSlot < 0 || endSlot < startSlot) {
    return externallyVisible;
  }
  if (totalSlots <= endSlot) totalSlots = endSlot + 1;

  for (int slot = startSlot; slot <= endSlot; ++slot) {
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      segmentOutputs.insert(slots[slot].wiring.outputSlotIndices[output]);
    }
  }

  for (int slot = 0; slot < totalSlots; ++slot) {
    const bool outsideRange = slot < startSlot || slot > endSlot;
    for (int input = 0; input < slots[slot].wiring.numInputs; ++input) {
      const int source = slots[slot].wiring.inputSourceIndices[input];
      if (source < 0) continue;
      consumedAnywhere.insert(source);
      if (outsideRange && segmentOutputs.count(source) != 0) {
        externallyVisible.insert(source);
      }
    }
  }

  if (requestedOutputSlotIndices != nullptr) {
    for (int requested = 0; requested < numRequestedOutputs; ++requested) {
      const int source = requestedOutputSlotIndices[requested];
      if (segmentOutputs.count(source) != 0) externallyVisible.insert(source);
    }
  }

  for (int slot = startSlot; slot <= endSlot; ++slot) {
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      const int source = slots[slot].wiring.outputSlotIndices[output];
      if (consumedAnywhere.count(source) != 0) continue;
      if (kernelspec::liveSlotOutputElided(slots[slot], output, externalInputs, numExternalInputs, outputSlots,
                                           totalOutputSlots, "computeExternallyVisibleOutputSlots"))
        continue;
      externallyVisible.insert(source);
    }
  }

  DSP_DIAG(SEGMENT,
           "computeExternallyVisibleOutputSlots: [%d-%d] produced=%d materialized=%d",
           startSlot, endSlot, static_cast<int>(segmentOutputs.size()),
           static_cast<int>(externallyVisible.size()));
  return externallyVisible;
}

/** Ordered functional tensor boundary used by SSA compiler backends. */
struct FunctionalGraphBoundary {
  std::vector<int> inputSourceIndices;
  std::vector<int> outputSlotIndices;
};

/**
 * Compute deterministic first-use inputs and producer-order visible outputs.
 * Internal values stay backend-local SSA values rather than becoming mutable
 * buffer arguments.
 */
inline FunctionalGraphBoundary computeFunctionalGraphBoundary(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    const int* requestedOutputSlotIndices = nullptr,
    int numRequestedOutputs = 0) {
  FunctionalGraphBoundary result;
  if (slots == nullptr || startSlot < 0 || endSlot < startSlot) return result;
  if (totalSlots <= endSlot) totalSlots = endSlot + 1;

  std::unordered_set<int> produced;
  std::unordered_set<int> seenInputs;
  for (int slot = startSlot; slot <= endSlot; ++slot) {
    for (int input = 0; input < slots[slot].wiring.numInputs; ++input) {
      const int source = slots[slot].wiring.inputSourceIndices[input];
      if ((source < 0 || produced.count(source) == 0) &&
          seenInputs.insert(source).second) {
        result.inputSourceIndices.push_back(source);
      }
    }
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      produced.insert(slots[slot].wiring.outputSlotIndices[output]);
    }
  }

  const auto visible = computeExternallyVisibleOutputSlots(
      slots, startSlot, endSlot, totalSlots, externalInputs, numExternalInputs,
      outputSlots, totalOutputSlots, requestedOutputSlotIndices,
      numRequestedOutputs);
  std::unordered_set<int> seenOutputs;
  for (int slot = startSlot; slot <= endSlot; ++slot) {
    for (int output = 0; output < slots[slot].wiring.numOutputs; ++output) {
      const int source = slots[slot].wiring.outputSlotIndices[output];
      if (visible.count(source) != 0 && seenOutputs.insert(source).second) {
        result.outputSlotIndices.push_back(source);
      }
    }
  }
  return result;
}

// ─── 3-phase argument reconstruction ─────────────────────────────────────────
//
// All MLIR-based backends build kernel arguments in the same order:
//   Phase 1: External inputs and pre-segment sources
//   Phase 2: Externally visible outputs
//   Phase 3: Internal intermediate outputs
//
// The ComputeExternalOutputsFn callback abstracts over which IR builder's
// computeExternallyVisibleOutputs() to call (CpuIRBuilder vs MlxIRBuilder). It
// receives the segment's bound arrays: an elided output (ADR-0141) is decided
// from the slot's input shapes and asserted against its own array.

using ComputeExternalOutputsFn = std::function<std::unordered_set<int>(
    NativeSlot* slots, int startSlot, int endSlot, int totalSlots,
    NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots, int totalOutputSlots)>;

/**
 * Build the argument mapping vector for a compiled MLIR segment.
 *
 * @param slots           The slot array
 * @param startSlot       First slot in segment (inclusive)
 * @param endSlot         Last slot in segment (inclusive)
 * @param externalInputs  External input arrays
 * @param numExternalInputs Number of external inputs
 * @param outputSlots     Output slot arrays
 * @param totalOutputSlots Total output slots
 * @param totalSlots      Total slots in plan
 * @param computeExternalOutputs  Callback to compute externally visible outputs
 * @return Ordered vector of ArgMapping entries matching kernel arg order
 */
inline std::vector<ArgMapping> buildArgMappings(
    NativeSlot* slots, int startSlot, int endSlot,
    NDArray** externalInputs, int numExternalInputs,
    NDArray** outputSlots, int totalOutputSlots,
    int totalSlots,
    const ComputeExternalOutputsFn& computeExternalOutputs) {

  std::vector<ArgMapping> mappings;

  DSP_DIAG(BACKEND, "buildArgMappings: BEGIN [%d-%d] extInputs=%d outputSlots=%d totalSlots=%d",
           startSlot, endSlot, numExternalInputs, totalOutputSlots, totalSlots);

  // Collect all internal outputs (produced within this segment)
  std::unordered_set<int> internalOutputs;
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      internalOutputs.insert(slots[i].wiring.outputSlotIndices[o]);
    }
  }

  std::unordered_set<int> seenSrc;

  // Phase 1: Input args (external + pre-segment sources)
  for (int i = startSlot; i <= endSlot; i++) {
    for (int inp = 0; inp < slots[i].wiring.numInputs; inp++) {
      int srcIdx = slots[i].wiring.inputSourceIndices[inp];
      if (seenSrc.count(srcIdx)) continue;

      bool isExternal = (srcIdx < 0);
      bool isPreSegment = (!isExternal && !internalOutputs.count(srcIdx));

      if (isExternal || isPreSegment) {
        NDArray* arr = planSourceArray(srcIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
        if (!arr) continue;

        seenSrc.insert(srcIdx);
        mappings.push_back({srcIdx, false});
      }
    }
  }

  // Phase 2: Output args (externally visible)
  auto externalOutputSet = computeExternalOutputs(slots, startSlot, endSlot, totalSlots, externalInputs,
                                                  numExternalInputs, outputSlots, totalOutputSlots);
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      int outIdx = slots[i].wiring.outputSlotIndices[o];
      if (!externalOutputSet.count(outIdx)) continue;
      if (seenSrc.count(outIdx)) continue;
      seenSrc.insert(outIdx);

      NDArray* arr = planSourceArray(outIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (!arr) continue;

      mappings.push_back({outIdx, true});
    }
  }

  // Phase 3: Internal intermediate outputs
  for (int i = startSlot; i <= endSlot; i++) {
    for (int o = 0; o < slots[i].wiring.numOutputs; o++) {
      int outIdx = slots[i].wiring.outputSlotIndices[o];
      if (seenSrc.count(outIdx)) continue;

      NDArray* arr = planSourceArray(outIdx, externalInputs, numExternalInputs, outputSlots, totalOutputSlots);
      if (!arr) continue;

      seenSrc.insert(outIdx);
      mappings.push_back({outIdx, true});
    }
  }

  int inputCount = 0, outputCount = 0;
  for (const auto& m : mappings) {
    if (m.isOutput) outputCount++; else inputCount++;
  }
  DSP_DIAG(BACKEND, "buildArgMappings: END [%d-%d] total=%d (inputs=%d outputs=%d)",
           startSlot, endSlot, (int)mappings.size(), inputCount, outputCount);

  return mappings;
}

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_BACKEND_COMMON_H
