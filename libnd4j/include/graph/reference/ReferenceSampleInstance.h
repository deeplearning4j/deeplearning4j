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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCESAMPLEINSTANCE_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCESAMPLEINSTANCE_H

// RowSampleInstance / ProbeExtents / buildRowSampleInstance live HERE, not in
// graph/kernelspec/RowDispatch.h: that header is transitively included by
// every declarable op TU (RowDispatch.h -> RowDispatchTemplates.h, which
// RowDispatch.h itself includes), so any change to its text invalidates the
// ccache entry for hundreds of translation units. This file is included only
// by the reference lane's own .cpp files and by
// graph/dispatch/impl/RowDispatchDescribe.cpp (which defines
// buildRowSampleInstance and extracts describeRowSample's former body into
// it) -- none of RowDispatch.h's other includers see this header at all.
//
// buildRowSampleInstance builds the SAME sample instance describeRowSample
// used to build and immediately discard, but fills it into a caller-owned
// instance that OWNS every array it allocated, so the reference lane harness
// can replay real data through it. describeRowSample (still declared,
// unchanged, in RowDispatch.h) is now a thin wrapper: build one locally on
// the stack, read its descriptor, let it go out of scope (RAII cleanup).
//
// That central builder is shape-focused: coverage/admission only ever reads
// the SlotDescriptor it produces, so its input arrays hold whatever the
// allocator happened to leave behind (every declared/literal operand is
// still set correctly -- fillDeclaredSampleOperands -- but ordinary "data"
// operands are not). The reference lane harness instead REPLAYS the same
// sample instance through two reference lanes and the row's own native op,
// so the comparison is only meaningful over real, non-degenerate data: this
// file re-fills every RUNTIME-classified input (kernelCoverageSampleOperandSource)
// deterministically (splitmix64, seeded by row/dtype/variant) after the
// central builder returns, and clamps an INDIRECT row's index operand back
// into range (the central builder's dummy 2-row tables make every legal
// index 0 or 1; a generic random fill would read out of bounds).

#include <array/NDArray.h>
#include <graph/NativeDynamicShapePlan.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RuntimeOracles.h>

#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

// The one knob kernelCoverageProbeInputShapes() (KernelLaneCoverage.cpp)
// turns to pick a row's sample shapes: its default reproduces today's exact
// probe ([4, 64] / MATMUL (8,16)x(16,6) / NORMALIZATION (1, 64) / CHANNEL
// [64] / REDUCED_AXES [1, 1]). The reference lane harness (graph/reference/)
// additionally drives it at a degenerate and an odd extent, so a bug an
// exact-power-of-two or exact-today's-probe shape happens to hide is not
// mistaken for a clean pass. Forward-declared (not defined) in
// KernelLaneCoverage.h, which only ever takes it by const reference.
struct ProbeExtents {
  LongType uniformRows = 4, uniformCols = 64;
  LongType matmulM = 8, matmulK = 16, matmulN = 6;
  LongType channelExtent = 64;
  LongType normParamCols = 64;
  const char* name = "probe";
  // >= 0: a BINARY_ELEMENTWISE row's every non-leading SAME_SHAPE operand is
  // presented at extent 1 along this axis of the [uniformRows, uniformCols]
  // index space ([rows, 1] for 1, [1, cols] for 0), so the broadcast binary
  // building block is checked against native on its own, before any composite
  // (a RowGraph's divide by a keepDims norm) relies on it. Declared after
  // `name` so existing positional initializers (KernelPrimitiveConformance.cpp)
  // keep their meaning.
  int broadcastAxis = -1;
  // A BINARY_ELEMENTWISE row's every non-leading SAME_SHAPE operand is presented
  // as one element (rank 0, the scalar a caller passes): the placement a vendor
  // may map on its own (a power by one exponent), which neither the identically
  // shaped default nor broadcastAxis reaches. Takes precedence over broadcastAxis.
  bool oneElementOperand = false;
  // > 0: a resize row that states its target size as iArgs 0 / 1 (height, width -- resize_nearest_neighbor,
  // resize_bilinear, resize_images) is presented with each target extent this many times the sample image's
  // (the sample's 4x4 image at 2 is 8x8) in place of its declared one. An integer-factor upscale is the
  // placement where a nearest index rule that equals the op's only at some sizes agrees with it
  // (RowDispatch.cpp's "nearest_index_rule"), so a vendor that claims that rule has a registration sample its
  // mapping resolves; the declared sample (non-integer 1.5 and 1.25 scales) keeps proving every lane's tap
  // bounds and axis order. Declared last so every existing positional initializer keeps its meaning.
  LongType resizeUpscale = 0;
  // true: every one-value operand (KernelOperandAlignment::FIRST_ELEMENT, a scalarBoundInputs ordinal), which the
  // default presents as rank 0, takes the shape its position would otherwise take ([uniformRows, uniformCols] for a
  // plain operand): the whole tensor a caller may pass for a value native reads at element 0 (simpo_loss_bp's
  // gradOut [3], apply_sgd's lr). Admission is shape-dependent -- one element of a multi-element operand is a strict
  // prefix READ (TensorLaneTable::prefixRejection) -- so the census admits a cell only when this form admits too
  // (KernelLaneCoverage.cpp cachedEngineLaneCoverage). Declared after resizeUpscale for the same reason.
  bool wholeOneValueOperands = false;
};

// `row`'s sample instance at `dtype` / `extents` on `device`, OWNING every
// array it builds (unlike describeRowSample, which discards them once it has
// read the resulting descriptor): a real NativeSlot wired over real NDArrays,
// plus the SlotDescriptor dispatchSlot needs.
//
// Non-copyable AND non-movable, like the NativeSlot it embeds (NativeSlot
// itself deletes all four special members -- "sub-structs manage their own
// memory"). Default-constructed in place by the caller (a plain local
// `RowSampleInstance instance;`, never heap-allocated) and filled in by
// buildRowSampleInstance through a non-const reference, so RAII cleanup (the
// destructor below) runs on every path out of the caller's scope, including
// an exception -- no smart pointers, no `new`/`delete`.
struct RowSampleInstance {
  graph::NativeSlot slot;
  SlotDescriptor descriptor;
  std::vector<NDArray*> inputs;
  std::vector<NDArray*> outputs;
  std::vector<LongType*> ownedShapeInfos;
  // Non-empty when the row's native shape function rejected this instance,
  // or every output came out empty (the "proves no emission" rule): the
  // instance is otherwise fully built (shapes/arrays exist), but neither a
  // lane nor the native op should be asked to run it.
  std::string rejection;

  RowSampleInstance() = default;
  RowSampleInstance(const RowSampleInstance&) = delete;
  RowSampleInstance& operator=(const RowSampleInstance&) = delete;
  RowSampleInstance(RowSampleInstance&&) = delete;
  RowSampleInstance& operator=(RowSampleInstance&&) = delete;
  ~RowSampleInstance();
};

// Fills in `instance` (a caller-owned, already default-constructed
// RowSampleInstance -- never heap-allocated) with `row`'s sample instance at
// `dtype` / `extents` on `device`. Defined in RowDispatchDescribe.cpp, next
// to describeRowSample, which is the thin wrapper over this that
// coverage/admission still use.
void buildRowSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                            const ProbeExtents& extents, RowSampleInstance& instance);

// describeRowSample (RowDispatch.h) at `extents`: the descriptor of `row`'s sample at `dtype` / `extents` on
// `device`, for a caller that reads only the descriptor. The sample is built on borrowed storage and dropped
// (RowDispatchDescribe.cpp's DescribedSampleStorage), so a description allocates and frees no sample buffer; a
// caller that runs the sample builds a RowSampleInstance instead. Defined in RowDispatchDescribe.cpp.
SlotDescriptor describeRowSample(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                 const ProbeExtents& extents);

// nativeAcceptsRowSample and nativeRowSampleOutputType, the native verdicts on a row's sample
// call, are runtime oracles (graph/kernelspec/RuntimeOracles.h): admission and catalog
// initialisation read them, so each answer is recorded on the bound emission-oracle tape.

// A fixed composition RowGraph's sample instance (KernelPrimitiveConformance.cpp):
// every real input's shape is the caller's own -- unlike RowSampleInstance,
// there is no registered row to infer it from a category. Non-copyable/
// non-movable like RowSampleInstance: a plain local, filled in place.
struct RowGraphProbeInstance {
  SlotDescriptor descriptor;
  std::vector<NDArray*> inputs;
  std::vector<NDArray*> outputs;

  RowGraphProbeInstance() = default;
  RowGraphProbeInstance(const RowGraphProbeInstance&) = delete;
  RowGraphProbeInstance& operator=(const RowGraphProbeInstance&) = delete;
  RowGraphProbeInstance(RowGraphProbeInstance&&) = delete;
  RowGraphProbeInstance& operator=(RowGraphProbeInstance&&) = delete;
  ~RowGraphProbeInstance();
};

// Allocates and deterministically fills instance.inputs at inputShapes[i]/
// dtype, except input i where fixedDtypeInputs[i] != DataType::UNKNOWN (a
// gather-style ids operand): allocated at that dtype instead and clamped
// into [0, fixedDtypeRange) after the same deterministic fill. Allocates
// instance.outputs[k] at outputShapes[k]/dtype for every k, uninitialized --
// one real output per entry, so a graph with graph.realOutputs > 1 (a later
// node reading an earlier node's real-output-bound result, then itself
// writing a second real output) gets every output allocated, not just the
// first. Fills instance.descriptor from the same arrays (operandOfShapeInfo),
// rejection always empty -- the caller's own shapes are always legal by
// construction. Defined in RowDispatchDescribe.cpp, reusing this TU's own
// operandOfShapeInfo.
// An output k with fixedDtypeOutputs[k] != DataType::UNKNOWN (a quantizer's INT8 codes, its FLOAT32 scales) is
// allocated at that dtype instead of `dtype`. An input i with a non-empty inputValues[i] holds those values
// (row-major, converted to its dtype) instead of the deterministic fill (and, fixed-dtype, instead of its fold into
// the range).
void buildRowGraphProbeInstance(DataType dtype, const std::vector<std::vector<LongType>>& inputShapes,
                                const std::vector<DataType>& fixedDtypeInputs, LongType fixedDtypeRange,
                                const std::vector<std::vector<LongType>>& outputShapes, const char* seedTag,
                                RowGraphProbeInstance& instance,
                                const std::vector<DataType>& fixedDtypeOutputs = std::vector<DataType>(),
                                const std::vector<std::vector<double>>& inputValues = std::vector<std::vector<double>>());

namespace reference {

// ProbeExtents (above) is the one knob kernelCoverageProbeInputShapes() turns
// to pick a row's sample shapes; its default reproduces today's exact probe
// ([4, 64] / MATMUL (8,16)x(16,6) / NORMALIZATION (1, 64) / CHANNEL [64] /
// REDUCED_AXES [1, 1]). The reference harness additionally tries a degenerate
// ([1,1] / matmul 1x1 x 1x1) and an odd ([3,37] / matmul 3x37 x 37x5) extent,
// so a bug an exact-power-of-two or exact-today's-probe shape happens to hide
// is not mistaken for a clean pass.
using kernelspec::ProbeExtents;

ProbeExtents referenceProbeExtents();
ProbeExtents referenceDegenerateExtents();
ProbeExtents referenceOddExtents();

// True when `row` declares its own operand shapes (sampleInputShapes),
// literal-valued inputs, or an INDIRECT source coordinate kind: its sample
// instance is pinned to exactly the shapes those declarations already fix, so
// trying the degenerate/odd extents on it would build an instance the row
// never actually describes at (SHAPE_VARIANT_UNDERIVABLE, not a second
// sample). The harness runs such a row at referenceProbeExtents() only.
bool referenceShapeVariantsDerivable(const KernelSpec& row);

// Named (variant, extents) pairs the harness actually builds a sample at for
// `row`: {"probe", referenceProbeExtents()} always, plus {"degenerate", ...}
// and {"odd", ...} only when referenceShapeVariantsDerivable(row).
std::vector<std::pair<std::string, ProbeExtents>> referenceSampleVariants(const KernelSpec& row);

// kernelspec::buildRowSampleInstance(row, dtype, device, extents, instance),
// with every RUNTIME-classified input filled with deterministic,
// non-degenerate data and every INDIRECT index operand kept in range. The data
// is written before native's shape function sizes the outputs
// (buildFilledRowSampleInstance, DelegationValueSweep.h), so the outputs are
// the ones native allocates for this data: the same shapes as the central
// builder's for every row whose shape ignores input values, and the data's own
// for one whose shape reads them (unique, unique_with_counts, listdiff).
//
// Fills `instance` in place, like buildRowSampleInstance: RowSampleInstance
// is non-copyable/non-movable (it embeds a NativeSlot), so it is never
// returned by value and never heap-allocated. The caller declares a plain
// local `RowSampleInstance instance;` and passes it in.
void buildReferenceSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                  const ProbeExtents& extents, RowSampleInstance& instance);

// Exposes fillDeterministic/referenceSeedFor (anonymous namespace,
// ReferenceSampleInstance.cpp) to RowDispatchDescribe.cpp's
// buildRowGraphProbeInstance: a RowGraph composition probe has no KernelSpec
// row to key referenceSeedFor's rowName/dtype/variant seed on, so it reuses
// the SAME generator through this thin wrapper rather than a second
// deterministic-fill implementation. `state` is the caller's running seed:
// pass a `uint64_t state = 0;` local the first call seeds from `seedTag`/
// `dtype` and every later call for the same instance advances.
void fillRowGraphProbeInputDeterministic(const std::string& seedTag, DataType dtype, NDArray* array,
                                         uint64_t& state);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCESAMPLEINSTANCE_H
