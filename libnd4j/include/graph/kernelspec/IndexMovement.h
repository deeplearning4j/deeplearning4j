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

#ifndef LIBND4J_KERNELSPEC_INDEXMOVEMENT_H
#define LIBND4J_KERNELSPEC_INDEXMOVEMENT_H

#include <system/common.h>

#include <array/DataType.h>

#include <cstdint>
#include <string>
#include <vector>

// The INDEX family's row-level contract (ADR-0141 M5 INDEX): the fixed,
// per-op structural facts for a DATA_MOVEMENT row whose sourceCoordKind is
// INDIRECT (KernelSpec.h) -- i.e. a row an index operand addresses, not this
// row's own layoutExpansion. Covers gather, gather_nd, embedding_lookup,
// legacy_pull_rows, get_rows_bp, and the scatter family (scatter_add/sub/
// mul/div/max/min/upd/update, scatter_nd, scatter_nd_update).
//
// IndexMovement states CONVENTIONS fixed per op (which operand is which,
// whether this op addresses one axis or a full coordinate tuple, whether
// out-of-range zero-fills or must be rejected) -- the actual per-invocation
// resolved values (the real axis read from an iArg or wired input, whether
// this call asked to check indices, whether this call asked for the
// race-free duplicate fold) are decoded per slot, not stored on the row,
// the same split ReduceArgSpec (row convention) / ReduceContract (resolved
// values) uses.
namespace sd {
namespace kernelspec {

// GATHER reads from `dataOperand` at `indexOperand`'s positions into the
// output. SCATTER writes `updatesOperand`'s values into a copy of
// `dataOperand` (or, when `dataOperand < 0`, into a fresh zero-initialized
// array shaped by `shapeOperand` -- scatter_nd's contract: no base data
// operand at all) at `indexOperand`'s positions.
enum class IndexDirection : uint8_t { GATHER = 0, SCATTER };

// How a duplicate index's writes fold together (SCATTER only; meaningless
// for GATHER, which never writes). REPLACE: scatter_nd_update/scatter_upd,
// last-fold-in-sorted-order wins. ADD/SUB/MUL/DIV/MAX/MIN: scatter_add/
// scatter_sub/scatter_mul/scatter_div/scatter_max/scatter_min, folded with
// the native pairwise op (pairwise::Add/Subtract/Multiply/Divide/
// MaxPairwise/MinPairwise) in ADR-0128's sorted-key grouping order when the
// invocation asks for the race-free fold.
enum class IndexMonoid : uint8_t { REPLACE = 0, ADD, SUB, MUL, DIV, MAX, MIN };

// A SCATTER row that reduces the data rows its ids name into a fresh output
// (ADR-0132, helpers/segment_semantics.h): segment_* and unsorted_segment_*.
// Output row s, column e is the reduction, in ascending row order, of every
// data row r with id[r] == s, in the op's accumulator type; a segment no row
// names takes the op's empty value. NONE: an ordinary scatter.
enum class SegmentReduction : uint8_t { NONE = 0, SUM, PROD, MAX, MIN, MEAN, SQRT_N };

// How a segment row treats an id outside [0, segments) (ADR-0204 (a)).
// VALIDATE: native's rule -- host-current ids are validated before every call
// (IndexCheckGuard's segment rule) and an out-of-range id refuses it; ids the
// host cannot read are the program's, which records the first violation on a
// lane binding device memory (ScatterIndexTemplates.h's segmentIndexProgramOf).
// DROP_OUTSIDE: the id adds nothing and records nothing -- a RowGraph
// KEYED_FOLD node's keys, computed on the device (bincount's values, a
// histogram's bins), whose ops drop or clamp them (bincount.cpp:48,
// histogram.h's histogramBin); the guard never runs and no refusal is
// armed (scatterIndexProgramOf rejects a status record for it).
enum class SegmentKeyDomain : uint8_t { VALIDATE = 0, DROP_OUTSIDE };

// A segment row whose output is shaped like its data rows (ADR-0132): output
// row r, column e is computed from the rows of r's own segment ids[r] -- every
// data row u with ids[u] == ids[r], in ascending row order -- by the same
// owner-computes program family as the segment reductions. NONE: the
// reduction into [segments] rows (SegmentReduction above), or an ordinary
// scatter.
//   GRADIENT          segment_*_bp / unsorted_segment_*_bp: the gradient of
//                     `segment` w.r.t. row r (helpers/segment_semantics.h's
//                     Grad* policies) from the segments' gradient
//                     (gradientOperand), whose rows are the segments; a row
//                     whose id names none of them has gradient 0. Output 1 is
//                     a copy of the ids. Native validates no id.
//   SOFTMAX           segment_softmax: the softmax of the segment's column
//                     (RowSoftmaxTemplates.h); iArg 0 is the number of
//                     segments K, and the ids are validated sorted and in
//                     [0, K).
//   SOFTMAX_GRADIENT  segment_softmax_bp: out[r] * (grad[r] - the segment's
//                     sum of grad * out) (OnlineSoftmaxTemplates.h
//                     softmaxGradient), out the forward output
//                     (forwardOperand) and grad gradientOperand.
enum class SegmentRowForm : uint8_t { NONE = 0, GRADIENT, SOFTMAX, SOFTMAX_GRADIENT };

const char* indexDirectionName(IndexDirection d);
const char* indexMonoidName(IndexMonoid m);
const char* segmentReductionName(SegmentReduction r);
const char* segmentRowFormName(SegmentRowForm f);

struct IndexMovement {
  IndexDirection direction = IndexDirection::GATHER;
  IndexMonoid monoid = IndexMonoid::REPLACE;
  // Input index of the index array. Always present.
  int indexOperand = -1;
  // Input index of the base/data array GATHER reads from or SCATTER writes
  // into; -1 when SCATTER builds a fresh zero-initialized output instead
  // (scatter_nd: no base operand, `shapeOperand` names the output shape).
  int dataOperand = -1;
  // Meaningful only when `dataOperand < 0`: input index of the desired
  // output shape array (scatter_nd's input 2).
  int shapeOperand = -1;
  // SCATTER only: input index of the values being scattered; -1 for GATHER.
  int updatesOperand = -1;
  // AFFINE-adjacent single-axis addressing (gather's iArg(0) or wired input
  // 2): the axis `indexOperand`'s values select along. -1 when this row
  // instead addresses a full coordinate tuple per index row (gather_nd,
  // scatter_nd, scatter_nd_update -- see `indexDepth`).
  int axis = -1;
  // > 0 for the full-coordinate-tuple family (gather_nd/scatter_nd/
  // scatter_nd_update): the fixed size of one index row, i.e. how many
  // leading axes of the data/output array one index addresses together.
  // 0 for the single-axis family (gather, embedding_lookup,
  // legacy_pull_rows, get_rows_bp, scatter_add/sub/mul/div/max/min/upd),
  // where one index element addresses exactly one position along `axis`.
  int indexDepth = 0;
  // True only for the embedding-style zero-fill contract (per_layer_embedding,
  // csr_edge_gather(_bp)): an out-of-range index reads/writes a zero row
  // instead of being rejected. False for gather/scatter_*, whose
  // out-of-range policy is the per-invocation `checkIndices` reject gate
  // (decoded per slot, not here) -- a row is one or the other, never both.
  bool zeroFillOutOfRange = false;
  // Deprecated scatter_update: indices and pairwise opcode are carried by
  // IArgs, not an index tensor. IArgs = [opcode, dimCount, dims..., count,
  // indices...]; updatesOperand is the second tensor. All destinations and
  // TAD dimensions must be validated before seeding/writing the output.
  bool tadIArgs = false;
  // [table, ids] reads table rows; [partition..., ids] stacks one whole
  // tensor per logical table row. Both use the last input for integer ids.
  bool stackedDataInputs = false;
  // GATHER only: an out-of-range id clamps into [0, extent - 1] (negative ids
  // are not wrapped) instead of reading a zero slice. legacy_pull_rows' own
  // copy loops clamp (legacy_indexing.cpp, NativeOps.cpp pullRows,
  // pullRowsKernel.cu); every other GATHER row zero-fills (ADR 0128). A
  // clamped id is never out of range, so these rows never reach the
  // checkIndices guard below.
  bool clampOutOfRange = false;
  // GATHER single-axis family only. >= 0: the iArg at this ordinal names the
  // TAD dimension of a rank-2 table and ids select along the table's OTHER
  // axis (a rank-1 table selects along axis 0); `axis` is then unused.
  // legacy_pull_rows: iArg(1) = TAD dimension. -1: `axis` above.
  int tadDimensionIArg = -1;
  // GATHER single-axis family only. >= 0: the iArg at this ordinal is how
  // many leading ids (C order over an index operand of any rank) are read;
  // the operand may hold more (legacy_pull_rows: iArg(0) = count). -1: every
  // id is read.
  int countIArg = -1;
  // SCATTER only: the segment reduction (SegmentReduction above). A segment
  // row's ids are always validated before it runs (IndexCheckGuard's segment
  // rule), never on request.
  SegmentReduction segment = SegmentReduction::NONE;
  // Segment rows only. true: segment_* -- the ids are non-negative and
  // ascending, and the output holds ids[n - 1] + 1 segments. false:
  // unsorted_segment_* -- every id lies in [0, numSegments), numSegments
  // being input 2's first element when the op has three inputs and iArg 0
  // otherwise.
  bool sortedSegments = false;
  // A row-shaped segment program (SegmentRowForm above). `segment` names the
  // reduction a GRADIENT differentiates and `updatesOperand` the data rows
  // (the logits of a softmax). Appended last: rows aggregate-initialize the
  // fields above positionally.
  SegmentRowForm segmentRows = SegmentRowForm::NONE;
  // GRADIENT / SOFTMAX_GRADIENT: input index of the gradient the program reads.
  int gradientOperand = -1;
  // SOFTMAX_GRADIENT: input index of the forward softmax output.
  int forwardOperand = -1;
  // Segment rows only (ADR-0204 (a)): appended last so positional aggregate
  // initializers stay valid. VALIDATE is the default and native's rule;
  // DROP_OUTSIDE skips the IndexCheckGuard segment rule -- the program's hit
  // test drops the id.
  SegmentKeyDomain keyDomain = SegmentKeyDomain::VALIDATE;
};

struct IndexMovementBinding {
  std::string reason;
  IndexMovement movement;
  std::vector<int> dataInputs;
  bool stackData = false;
  bool supported() const { return reason.empty(); }
};

inline IndexMovementBinding bindIndexMovement(const IndexMovement& convention, int numInputs) {
  IndexMovementBinding binding;
  binding.movement = convention;
  if (convention.stackedDataInputs) {
    if (numInputs < 2) { binding.reason = "indexed table requires data and ids"; return binding; }
    binding.movement.indexOperand = numInputs - 1;
    binding.stackData = numInputs > 2;
    for (int i = 0; i < numInputs - 1; ++i) binding.dataInputs.push_back(i);
  } else if (convention.dataOperand >= 0) binding.dataInputs.push_back(convention.dataOperand);
  return binding;
}

// ---------------------------------------------------------------------------
// ADR-0145 applied to this INDIRECT GATHER/SCATTER family (`checkIndices`):
// one shared, row-derived runtime guard, decoded once per slot from this
// row plus the slot's own checkIndices bArg/axis iArg, and consumed
// identically by every lane (CPU-MLIR, Triton, NVRTC, PTX, Vulkan). Unlike
// LayoutRuntimeGuard (kernelspec/LayoutContract.h), which bounds one scalar
// operand against one limit, this guard COUNTS how many elements of a whole
// index array are out of range -- the exact predicate verified identical
// (by direct read) across every native call site this unifies: the shared
// CPU helper ops::helpers::checkIndices's own template (helpers/cpu/
// scatter.cpp: `value < 0 || value >= sizeAt(shapeRef, axis == -1 ?
// coords[rank-1] : axis)`) and gather.cpp/gatherNd.cpp's own
// gatherCountBadIndices_/gatherNdCountBadIndices_ (both the same rule).
// checkIndexMovementOnHost (graph/dispatch/IndexMovementSlot.h) is a pure host loop over a host-actual index
// array, not a call into ops::helpers::checkIndices: that entry point throws on indices that are not
// host-actual, while the guard returns DEVICE_RESIDENT for them and leaves them to the gather/scatter kernels'
// device record (execution/KernelStatusRecord.h).
enum class IndexCheckGuardCase : uint8_t {
  // checkIndices was not requested for this slot, or the row is outside
  // this guard's family (zeroFillOutOfRange rows -- per_layer_embedding,
  // csr_edge_gather -- keep their own zero-fill contract and never reach
  // this guard; tadIArgs rows -- scatter_update -- carry no index tensor).
  NONE = 0,
  // The index operand's plan source is a frozen constant: validate exactly
  // once, before capture ever starts (ADR-0145 case (i)).
  FROZEN_CONSTANT,
  // The index operand's plan source is an external input (a placeholder or
  // a graph variable): host-visible but free to change between replays of
  // the same compiled plan, so it is re-validated on every arg-table
  // refresh, reading the freshly staged host buffer the refresh already
  // holds (ADR-0145 case (ii)).
  EXTERNAL_INPUT,
  // The index operand is produced on-device by an upstream op in this plan:
  // no safe host read exists without a capture/replay-breaking readback.
  // The caller must decline the invocation for this reason alone (ADR-0145
  // case (iii)) -- never silently skip the guard instead.
  DEVICE_PRODUCED,
};

// Resolved-value counterpart to this row's static IndexMovement (the same
// IndexMovement/IndexCheckGuard split ReduceArgSpec/ReduceContract and
// LayoutContract's LayoutRuntimeGuard already use). Built once per slot by
// describeIndexCheckGuard; every field is already decoded, so a caller never
// re-derives the bArg index, the axis convention, or the message text.
struct IndexCheckGuard {
  IndexCheckGuardCase guardCase = IndexCheckGuardCase::NONE;
  // IArg-owned indices are immutable frozen constants without an NDArray.
  bool literalIndicesPresent = false;
  std::vector<LongType> literalIndices;
  // Row-relative operand ordinals (IndexMovement's own indexOperand/
  // dataOperand, copied through unchanged), for a build-time caller that
  // already has its own direct per-operand accessor (Vulkan/Triton/NVRTC/
  // PTX's own in(i)/out(i)-style helpers) and so never needs the
  // plan-source indirection below. shapeRefIsOutput mirrors the same
  // SCATTER-checks-output / GATHER-checks-data-input rule documented on
  // indexSrc/shapeRefSrc; shapeRefOperand is only valid when it is false.
  int indexOperand = -1;
  bool shapeRefIsOutput = false;
  int shapeRefOperand = -1;
  // Pre-resolved plan-source indices, in the exact same convention every
  // lane's own operand resolver already uses (NativeSlot::wiring's own
  // convention: < 0 is an external input at -(src + 1), >= 0 is a prior
  // slot's output): < 0 is an external input at -(src + 1), >= 0 is a
  // slot's output -- the same two-array (internalSlotOutputs/outputSlots,
  // externalInputs) resolve() every lane already has for every other
  // operand. Resolved once by describeIndexCheckGuard (which has the
  // NativeSlot in scope) so a cached guard can be re-resolved against a new
  // set of replay buffers without needing the slot again -- the same
  // design LayoutContract's LayoutRuntimeGuard uses.
  //
  // indexSrc: the index array. shapeRefSrc: what the index values are
  // bounds-checked against -- SCATTER directions always check against this
  // slot's own output (native's own helpers::checkIndices call sites always
  // pass `output`, never `data`), so shapeRefSrc is this slot's own output
  // slot (slot.wiring.outputSlotIndices[0], already in the same resolve()
  // space); GATHER directions check against their own data input (native's
  // gather.cpp/gatherNd.cpp check against `input`, i.e. mv.dataOperand's
  // resolved source).
  int indexSrc = -1;
  int shapeRefSrc = -1;
  // INT_MIN (indexDepth > 0: gather_nd/scatter_nd/scatter_nd_update/add/sub):
  // evaluate component (rank-1) of each index row against
  // shapeRef.sizeAt(component). Otherwise every index element is evaluated
  // against shapeRef.sizeAt(axis) (scatter's single-axis family's row-level
  // axis, or gather's own axis iArg, which may be negative: it is normalized
  // against shapeRef's rank at evaluation, as gather.cpp normalizes it).
  int axis = -1;
  // GATHER naming its axis by a tensor (gather's input 2, indexReadAxisInput):
  // the checked axis is that tensor's value at check time, never iArg(0).
  // axisOperand is its row-relative ordinal and axisSrc its plan source (the
  // indexSrc convention); axisOperand < 0 when `axis` above is authoritative.
  int axisOperand = -1;
  int axisSrc = -1;
  // Upper-cased row name, decoded once here -- never a per-op literal
  // table. Native's own REQUIRE_TRUE text is always "<NAME> OP: please
  // check elements of indices-array, total number of wrong elements is
  // %lld!", NAME being the op's own registered name (verified identical
  // across gather.cpp/gatherNd.cpp/scatter_*.cpp/scatter_nd*.cpp).
  std::string opNameUpper;
  // Segment rows (IndexMovement::segment != NONE) replace the checkIndices
  // count with the segment ops' own rules, read in the ids' logical (C) order
  // through helpers/segment_semantics.h, the predicates native validates with:
  //   sorted    no id is negative or smaller than the id before it, and the
  //             output holds ids[n - 1] + 1 segments (0 without ids);
  //   unsorted  numSegments is not negative, every id lies in
  //             [0, numSegments), and the output holds numSegments segments.
  // The segment-count checks hold a compiled program to the extent its output
  // was sized for. A violation is native's REQUIRE_TRUE text, named by opName.
  SegmentReduction segment = SegmentReduction::NONE;
  bool sortedSegments = false;
  // A row-shaped program that validates its ids (IndexMovement::segmentRows):
  // its output is shaped like the data rows, so there is no segment count to
  // hold it to. sortedSegments: segment_softmax, whose ids are sorted and lie
  // in [0, K), K being `countLiteral` (iArg 0), in that order. Otherwise
  // unsorted_segment_prod_bp, whose ids lie in [0, numSegments). Each with
  // the op's own messages. `segment` stays NONE.
  bool rowShapedSegments = false;
  // Unsorted only: numSegments is input `countOperand`'s first element, read
  // through `countSrc` (the indexSrc convention), when the op has three
  // inputs (unsorted_segment_prod_bp: four); otherwise countOperand is -1 and
  // `countLiteral` (iArg 0) holds it, countGiven false when the slot carries
  // no iArg 0 either.
  int countOperand = -1;
  int countSrc = -1;
  LongType countLiteral = 0;
  bool countGiven = false;
  // The row name as native spells it in a segment message ("segment_max").
  std::string opName;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_INDEXMOVEMENT_H
