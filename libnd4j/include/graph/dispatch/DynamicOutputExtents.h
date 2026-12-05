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

#ifndef LIBND4J_KERNELSPEC_DYNAMICOUTPUTEXTENTS_H
#define LIBND4J_KERNELSPEC_DYNAMICOUTPUTEXTENTS_H

// G1 (lowering-parity audit gap): the lane-neutral GROW/SHRINK orchestration
// for a data-dependent output extent (ADR-0144: where/where_np's 1-input
// coordinate forms, unique, unique_with_counts, listdiff -- any
// OP_TRAIT_DYNAMIC_OUTPUT_SIZE slot admitted by a compiled lane).
//
// Originally this orchestration was hand-written, independently, inside
// TritonGraphBackend_execute.cu's executeSegment(..., DynamicOutputResizer*)
// overload and inside OpenVinoGraphBackend.cpp's runIsland pre/post-infer
// steps. Both shapes were identical -- "for every hasDynamicOutputSize()
// slot in this range, resolve its contract, [grow before launch | read back
// the true extent and shrink after launch]" -- with nothing lane-specific in
// the control flow itself. This header promotes that shared shape to one
// place; LAUNCH (the actual kernel/program execution) stays entirely outside
// it, since that is the one phase with nothing in common across lanes.
//
// What is still irreducibly lane-specific, and stays out of this header:
//   - how a lane locates the compacted count on its own device/host state
//     (Triton: a cached sub-kernel's generic-scratch byte offset; OpenVINO:
//     none, the host inference call already returns the real tensor shape);
//   - how a lane actually reads that count back to the host. This is the one
//     seam exposed below as DynamicExtentCountReader. A lane with no
//     device-side readback at all (OpenVINO) implements it trivially; a lane
//     whose only way to know the true count requires a genuine host-blocking
//     wait (Triton's cudaEventSynchronize, confined to a region proven never
//     captured/replayed) implements it with that same scoped exception --
//     this header does not relax or hide that requirement, and a lane with
//     no safe way to satisfy it yet must report itself NOT available
//     (DynamicExtentCountReader::available()) rather than guess.
//
// Freeze/replay interaction: by construction (NativeSlot::isCapturable(),
// untouched by ADR-0144 or this header) a data-dependent-extent segment is
// never a CUDA-graph-capture/Vulkan-command-buffer-replay candidate; it is
// compiled-lane-eligible only. shrinkDataDependentOutputs() therefore
// requires its caller to pass provenNonCaptured=true, asserting -- not
// merely hoping -- that the caller has already independently confirmed it is
// not inside a captured/replayed region (mirroring Triton's existing
// DebugHelper::streamIsBeingCaptured() fail-closed check). Passing false (the
// default-safe value) always fails closed.

#include <array/DataType.h>
#include <graph/GraphBackend.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <system/common.h>

#include <string>
#include <vector>

namespace sd {

class NDArray;

namespace graph {
struct NativeSlot;
}  // namespace graph

namespace kernelspec {

// Pure NativeSlot/shape logic -- nothing device-specific. Resolves the live
// CoordinateCompactionContract for `slotIndex` from already-produced live
// shapes (externalInputs/outputSlots), then widens every data-dependent
// output to the same central upper-bound contract compilation used
// (widenCompactionContractToUpperBound), so a caller can ask which outputs
// are data-dependent in length and what their upper-bound shape is.
//
// `engine` + `deviceOrdinal` select the DeviceProfile (kernelspec::
// findDeviceProfile) the live dispatchSlot() re-read uses; the caller
// resolves its own ordinal (cudaGetDevice(), VulkanDeviceManager::
// currentDeviceId(), ...) -- this function has no device API dependency of
// its own, which is what makes it shareable across lanes.
bool resolveCompactionContractForSlot(const char* engine, int deviceOrdinal, graph::NativeSlot* slots,
                                      int slotIndex, NDArray** externalInputs, int numExternalInputs,
                                      NDArray** outputSlots, int totalOutputSlots,
                                      CoordinateCompactionContract& outContract, std::string& reason);

// The exact native DECLARE_SHAPE_FN convention per compaction kind/output
// operand (where.cpp, generic/boolean/where_np.cpp, unique.cpp,
// listdiff.cpp), parameterized on `length` so the same construction serves
// both the pre-launch grow (length = upper bound) and the post-launch
// shrink (length = the just-read-back true count).
//
// `dtype` is the caller's requested storage for this output; it is honoured,
// never silently substituted. where_np's 1-input coordinate form is the one
// compaction kind whose native DECLARE_SHAPE_FN (generic/boolean/where_np.cpp)
// hardcodes its output dtype to INT64 regardless of what the dispatcher's
// contract carries -- `kind == WHERE_NP` therefore fails closed (returns
// nullptr, `reason` set) when `dtype` is anything else, instead of quietly
// building an INT64 shape under a different label. Every other kind here
// already builds with the `dtype` it was given. Returns nullptr only for
// that WHERE_NP dtype mismatch; every other input combination this function
// is called with from `growDataDependentOutputs`/`shrinkDataDependentOutputs`
// (an already-`ok()` CoordinateCompactionContract) succeeds.
const LongType* buildCompactionOutputShapeInfo(KernelSpec::CompactionKind kind, int outputIndex, int rank,
                                               DataType dtype, LongType length, std::string& reason);

// ADR-0144: the shape info of data-dependent output `outputIndex` of `slot` at
// its static upper bound, derived from the slot's INPUT operands alone. A
// data-dependent output has no shape until a kernel has run once, so admission
// (kernelspec::describeSlot) cannot read one for a never-executed slot; this is
// the description it uses instead -- the very shape compactionProgramOf()
// requires the program to be built at and growDataDependentOutputs() grows the
// live output to before launch.
//
// It reuses the central contract builders and invents no sizing rule of its own:
// the output operands handed to describeCompactionContract are placeholders
// that satisfy the contract's structural invariants (the declared dtype of each
// output per native DECLARE_SHAPE_FN, extents equal to the first input's
// length), and widenCompactionContractToUpperBound replaces every
// data-dependent extent with the bound it derives from the inputs. The shape is
// then built by buildCompactionOutputShapeInfo, exactly as the grow phase does.
//
// Returns nullptr, with `reason` set, when the slot's row has no compaction
// program, the operands do not form a valid compaction contract, or output
// `outputIndex` is not data-dependent in length (the 3-input where/where_np
// forms, in_top_k, unique's inverse indices). The caller keeps its own
// rejection for every such output.
const LongType* dataDependentOutputUpperBoundShapeInfo(const graph::NativeSlot& slot,
                                                       const std::vector<CompactionOperand>& inputs,
                                                       int outputIndex, std::string& reason);

// The second way a data-dependent extent is sized. A compaction program
// (above) counts its own result on the device, so its output is grown to an
// upper bound before launch and shrunk to the read-back count after. A
// segment program (segment_sum/prod/max/min/mean) cannot do that: its extent
// is one past the last id, which no shape bounds. Its extent is instead the
// op's own shape function evaluated on the host, over operands the slot's
// segment guard (describeIndexCheckGuard) already holds there -- a frozen
// constant or an external input, never a value an op of the same plan
// produces (describeSlot declines that case before it reaches an output).
// The extent is then exact before launch: grow sizes the output to it, and
// shrink has nothing to read back.
bool hostShapesDataDependentExtent(const graph::NativeSlot& slot);

// The exact shape info of output `outputIndex` of a slot for which
// hostShapesDataDependentExtent holds, from the op's own calculateOutputShape()
// over `inputs` (one per slot input, in wiring order) -- the call slot-by-slot
// execution makes. The shape function reads values only from the operands the
// guard holds on the host (the ids, and numSegments when a tensor carries it);
// those need their live array. Every other input lends only its shape: its
// live array when there is one, else `recordedShapes[i]` (the plan's recorded
// shape of that input, as admission describes it before the first execution;
// may be empty when every input is live). The result is a ConstantShapeHelper
// entry. Returns nullptr, with `reason` set, when the slot is not host-shaped,
// a value operand has no live array, another input has neither a live array
// nor a recorded shape, or the shape function throws or returns no such output.
const LongType* hostShapedOutputShapeInfo(const graph::NativeSlot& slot, const std::vector<NDArray*>& inputs,
                                          const std::vector<const LongType*>& recordedShapes, int outputIndex,
                                          std::string& reason);

// The one shape a compiled program is built at for output `outputIndex` of a
// slot with a data-dependent extent: the host-shaped extent (above), or for a
// compaction program the upper bound of a data-dependent output
// (dataDependentOutputUpperBoundShapeInfo) and the exact input-fixed extent of
// any other output (unique's inverse indices: the input's length, as native
// states it). describeSlot binds it, growDataDependentOutputs sizes the live
// output to it before launch, and a lane's module fingerprint folds it. The
// live output array never names it: before the first launch there is none,
// and after a shrink it holds the previous execution's count. `inputs` /
// `recordedShapes` follow hostShapedOutputShapeInfo; a compaction program
// reads input shapes only. Returns nullptr, with `reason` set, when the slot
// has no data-dependent extent or its operands form no program.
const LongType* dataDependentOutputProgramShapeInfo(const graph::NativeSlot& slot,
                                                    const std::vector<NDArray*>& inputs,
                                                    const std::vector<const LongType*>& recordedShapes,
                                                    int outputIndex, std::string& reason);

// The one device-specific seam a lane must implement to take part in
// shrinkDataDependentOutputs(): read back the true compacted count for
// `slotIndex`'s already-resolved `contract`.
class DynamicExtentCountReader {
 public:
  virtual ~DynamicExtentCountReader() = default;

  // False means this lane has no safe, wired way to perform this readback
  // yet (e.g. the scoped host-blocking-wait exception this requires has not
  // been approved for this lane). shrinkDataDependentOutputs() fails closed
  // immediately when this is false, without attempting readBackCount() --
  // a lane in this state must therefore never be admitted onto a
  // data-dependent-extent segment in the first place (its LaneTableTraits::
  // dataDependentExtents / GraphBackendPlanningPolicy::
  // supportsDataDependentExtents must stay false), so this check is
  // defense-in-depth, not the primary gate.
  virtual bool available() const { return true; }

  // `stream` is the lane's own stream/queue handle (cudaStream_t, VkQueue-
  // adjacent handle, ...), opaque to this header. Returns false on any
  // failure (device error, unavailable reader); outCount is only valid on a
  // true return. `reason` carries the lane's own specific failure text (e.g.
  // "no cached generic-scratch buffer for data-dependent slot N") so a
  // caller retargeting an existing implementation (Triton) can preserve its
  // exact prior error strings instead of collapsing every reader failure
  // into one generic message; left empty, shrinkDataDependentOutputs() falls
  // back to its own generic text.
  virtual bool readBackCount(int slotIndex, const CoordinateCompactionContract& contract, void* stream,
                             LongType& outCount, std::string& reason) = 0;
};

// GROW (lane-neutral): for every hasDynamicOutputSize() slot in
// [startSlot, endSlot], resolve its contract and widen every data-dependent
// output to its upper-bound shape via `resizer` (a host-shaped slot --
// hostShapesDataDependentExtent -- is sized to its exact shape instead)
// (DynamicOutputResizer::resizeDynamicOutputSlot -- zero-copy reuse once a
// slot's cached buffer already reaches the requested size). The caller's
// compiled kernel/program must already address/stride/bound every such
// output at this same upper bound, so it can never write past it regardless
// of the true count a later call discovers.
//
// Fails closed (returns a non-OK Status, `failReason` set) when: a contract
// cannot be resolved, an output slot index is out of range, or `resizer`
// returns null. Never silently skips a data-dependent output.
Status growDataDependentOutputs(const char* engine, int deviceOrdinal, graph::NativeSlot* slots, int startSlot,
                                int endSlot, NDArray** externalInputs, int numExternalInputs, NDArray** outputSlots,
                                int totalOutputSlots, graph::DynamicOutputResizer* resizer, std::string& failReason);

// SHRINK (lane-neutral control flow; device-specific readback via `reader`):
// for every hasDynamicOutputSize() slot in [startSlot, endSlot] whose
// contract has at least one data-dependent output, read back the true
// count through `reader` and resize each such output down to its true,
// per-op shape (buildCompactionOutputShapeInfo, matching each native op's
// own DECLARE_SHAPE_FN exactly). A host-shaped slot already holds its exact
// extent from the grow phase and is skipped.
//
// `provenNonCaptured` must be true: the caller's own responsibility to have
// already confirmed (its own capture/replay-state check) that this call can
// never be reached from inside a captured/replayed region. Fails closed
// (without calling reader.readBackCount() or reader.available()) when false.
//
// Fails closed when: provenNonCaptured is false, reader.available() is
// false, a contract cannot be resolved, the readback itself fails, or the
// readback count exceeds the slot's already-grown upper bound. Never
// silently falls back to a native/slot-by-slot execution of the segment --
// that decision belongs to the caller, not to this function.
Status shrinkDataDependentOutputs(const char* engine, int deviceOrdinal, graph::NativeSlot* slots, int startSlot,
                                  int endSlot, NDArray** externalInputs, int numExternalInputs,
                                  NDArray** outputSlots, int totalOutputSlots, graph::DynamicOutputResizer* resizer,
                                  DynamicExtentCountReader& reader, void* stream, bool provenNonCaptured,
                                  std::string& failReason);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DYNAMICOUTPUTEXTENTS_H
