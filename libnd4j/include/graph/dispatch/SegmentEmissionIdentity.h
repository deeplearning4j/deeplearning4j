/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
// The identity of what a lowering lane's emitted segment kernel bakes beyond
// the plan's segment shape key -- the one definition every process-wide
// compiled-segment cache keys on (Triton GPU, Triton CPU, Hexagon).
//
// A lane that emits through the central dispatch writes every SCALAR_PARAM
// and argument as a literal (RowDispatch::scalars) and every operand's dtype,
// extents and strides into the generated code (loadTensor / storeTensor
// addressing, the stage grid, the scratch sizes), for the segment's boundary
// operands and for the intermediates its members produce and consume inside
// the range alike. NativeDynamicShapePlan::computeSegmentShapeKey states part
// of that: the start and end slot, each member's op hash, wiring and
// compilation arguments, the boundary operands' layouts and the
// requested-output set. It is not enough on its own:
//   - it never sees a segment-internal operand, so a FLOAT32 and an INT8
//     intermediate (the INT8 KV-cache path), or two internal layouts, of one
//     range under one key would share a kernel;
//   - its symbolic range form deliberately groups the extents of a dynamic
//     dimension, which the emitted code bakes;
//   - its frozen form is reused without being recomputed.
// This identity therefore states, independently of that key, every member's
// op identity and argument values (tArgs bit-exact, bArgs, dArgs, sArgs, and
// the iArgs through ADR-0194 section 6b's one runtime-IArg projection,
// slotCompilationIArgs: a runtime-state IArg -- the sampling seed, the
// generated offset, the SHAPE_TABLE sizes -- is bound at execution, never
// baked, so only its class enters) and the layout of every member operand
// (boundary and internal, inputs and outputs). It is combined with the plan shape key in a cache key,
// never used in its place. A singleton dimension's stride is canonicalized to
// 0: its coordinate is always 0, so the stride never reaches an address.
//
// Lanes whose artifacts are owned by one plan segment and re-verified against
// the live binding (CPU-MLIR's CompiledBindings, the NVRTC/PTX
// JitSegmentCacheKey with its segment instance and semantic binding
// fingerprint) and lanes whose cache is content-addressed by the emitted
// module itself (Vulkan's pipelineCacheKey over the MLIR text) do not need it.

#ifndef LIBND4J_KERNELSPEC_SEGMENT_EMISSION_IDENTITY_H
#define LIBND4J_KERNELSPEC_SEGMENT_EMISSION_IDENTITY_H

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>

#include <cstdint>

namespace sd {
namespace kernelspec {

// FNV-1a over [startSlot, endSlot]'s members in slot order: each member's op
// hash, legacy (family, opNum) and argument values (its iArgs projected by
// slotCompilationIArgs, which caches the slot's rule on its SlotPhase -- hence
// the non-const slots), then for each of its inputs and outputs the
// plan source, whether a live array with a valid shape backs it, and that
// array's dtype, rank, extents and (singleton-canonicalized) strides. A plan
// source < 0 is external input -(source + 1); >= 0 is an output slot.
uint64_t segmentEmissionIdentity(graph::NativeSlot* slots, int startSlot, int endSlot,
                                 NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                 int totalOutputSlots);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_SEGMENT_EMISSION_IDENTITY_H
