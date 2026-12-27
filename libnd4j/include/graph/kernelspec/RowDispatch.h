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

// The one row dispatcher (ADR-0137 Decision addendum, ADR-0141).
//
// There is ONE table: the KernelSpec registry (KernelSpecOpTable.cpp rows).
// There is ONE dispatcher: this header. It is the only code anywhere that
// reads a row's category / expansion fields to pick the row's program, and
// the only code that selects a KernelTemplates.h / MapTemplates.h /
// NormStageTemplates.h template for that program. Backends LOWER: a backend
// registers its KernelLane tables (the ExprOp / TensorOp translations) once,
// implements the minimal lane interface documented in section 5, and does
// nothing else. No backend owns an op catalog, an op table, a per-op
// emitter, a per-category router, or coverage / census code.
//
// The flow, identical for production admission, emission and coverage:
//
//   live slot (NativeSlot + arrays)   row sample literals (coverage)
//            |  describeSlot / describeBoundSlot     |  describeRowSample
//            v                                       v
//                         SlotDescriptor  (a VALUE: no NativeSlot, NDArray
//                                          or pointer fields; a lane that
//                                          emits inside an MLIR pass carries
//                                          it in attributes)
//                               |  dispatchSlot
//                               v
//                         RowDispatch  (row, program kind, contract,
//                                       compute / storage types, scalars,
//                                       or why the row runs NATIVE)
//                  |  admitDispatch            |  emitDispatch
//                  v                           v
//      "" iff the lane's tables translate   the templates, driven through
//      every primitive the program reaches  the lane's tables + interface
//
// A row whose program needs a primitive a lane's tables do not translate runs
// NATIVE; that is the only fallback, and it is decided before a plan starts.
// Coverage per backend is computed from the central table alone: for every
// row and every dtype it accepts, dispatchSlot(describeRowSample(row, dtype))
// then admitDispatch on each registered lane table (KernelLaneCoverage.h).

#ifndef LIBND4J_KERNELSPEC_ROW_DISPATCH_H
#define LIBND4J_KERNELSPEC_ROW_DISPATCH_H

#include <graph/RandomGenerator.h>
#include <graph/kernelspec/ArithmeticSequenceContract.h>
#include <graph/kernelspec/AttentionContract.h>
#include <graph/kernelspec/CompilationIArgRule.h>
#include <graph/kernelspec/ConstantGenerationContract.h>
#include <graph/kernelspec/ContractTemplates.h>
#include <graph/kernelspec/ConvolutionContract.h>
#include <graph/kernelspec/ConvolutionSchedule.h>
#include <graph/kernelspec/CoordinateCompactionContract.h>
#include <graph/kernelspec/CtcContract.h>
#include <graph/kernelspec/DelegationVendorOpList.h>
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/DeviceProfile.h>
#include <graph/kernelspec/EinsumContract.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/FusionHazards.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/KvCachePositionTemplates.h>
#include <graph/kernelspec/PagedKvAppendContract.h>
#include <graph/kernelspec/LayoutContract.h>
#include <graph/kernelspec/LinalgContract.h>
#include <graph/kernelspec/LossReductionContract.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/OptimizerUpdaterContract.h>
#include <graph/kernelspec/OrderContract.h>
#include <graph/kernelspec/RandomGenerationContract.h>
#include <graph/kernelspec/RecurrentLayerContract.h>
#include <graph/kernelspec/RecurrentScanContract.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RotationContract.h>
#include <graph/kernelspec/RuntimeShapeTable.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/ScatterUpdateContract.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <graph/kernelspec/StageSchedule.h>
#include <graph/kernelspec/TokenFilterContract.h>
#include <graph/kernelspec/TokenSamplerContract.h>
#include <graph/kernelspec/TriangularSolveContract.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/WindowInvocation.h>
#include <system/common.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace sd {
namespace kernelspec {

// ---------------------------------------------------------------------------
// 1. The slot, as a value.
// ---------------------------------------------------------------------------

// SlotOperand, SlotDescriptor, OperandRole, RuntimeStateContent,
// operandBindsLive, operandLiveType and viewAsStorageInteger live in
// SlotDescriptor.h, which every contract header includes.

// `operand`'s own StridedSpan (VendorTensorLayout.h): the checked low/high
// element reach of `operand.shape` / `operand.strides` alone, ignoring
// `values` / role / id. The CPU-MLIR lane's argumentBase hook and
// FusedKernelAbi's host-side pointer bias are the same `low` (ADR-0141 "One
// strided element address"): one computation, read from two sides of the
// same bias.
StridedSpan stridedSpanOf(const SlotOperand& operand);

// describeSlot / describeBoundSlot, the readers of a live NativeSlot and its
// arrays, are in RowDispatchSlot.h.

// The descriptor of `row` at `dtype` on `device` built from the row's own
// sample literals (sampleInputShapes, iArgDefaults, literalIntInputs,
// sampleStringArgs, ...) and its native shape function. Coverage runs
// exactly the production dispatcher on it.
SlotDescriptor describeRowSample(const KernelSpec& row, DataType dtype, const DeviceProfile& device);

// ---------------------------------------------------------------------------
// 2. The row dispatch.
// ---------------------------------------------------------------------------

// Which of the EXISTING program / contract describers decides the row: one
// enumerator per describer, no new taxonomy. NATIVE: the row has no
// primitive program (or its describer declined this slot), so it runs as the
// native op on every lane.
enum class RowProgramKind : uint8_t {
  NATIVE = 0,
  MAP,                  // planKernelExprMap (body rows, index reads, fused chains)
  CAST,                 // castProgram (body-less IDENTITY / CAST rows)
  REDUCE,               // describeReduceContract + reduceProgramOf
  NORM,                 // describeNormContract + normProgramOf
  LOSS_REDUCTION,       // describeLossReductionContract + lossReductionProgramOf
  MATMUL,               // describeMatmulContract + matmulProgramOf
  ORDER,                // describeOrderContract
  ATTENTION,            // describeAttentionContract
  RECURRENT_SCAN,       // describeRecurrentScanContract
  SCAN,                 // describeScanContract
  ARITHMETIC_SEQUENCE,  // describeArithmeticSequenceContract
  ROTATION,             // describeRotationContract
  POSITION_BIAS,        // describePositionBiasContract
  LAYOUT,               // describeLayoutContract
  ONE_HOT,              // describeOneHotContract
  EYE,                  // describeEyeContract
  SEQUENCE_MASK,        // describeSequenceMaskContract
  LINSPACE,             // describeLinspaceContract
  SHAPE_METADATA,       // describeShapeMetadataContract
  BROADCAST_SHAPE,      // describeBroadcastShapeContract
  REDUCTION_SHAPE,      // describeReductionShapeContract
  DTYPE_LIMIT,          // describeDtypeLimitContract
  FILL,                 // describeFillContract
  SCALAR_FILL,          // describeScalarFillContract
  TOKEN_FILTER,         // describeTokenFilterContract
  TOKEN_SAMPLER,        // describeTokenSamplerContract
  ATTENTION_BP,         // describeAttentionBpContract
  CONVOLUTION,          // describeConvolutionContract (+ convolutionColumnProgramOf)
  WINDOW,               // describeWindowInvocation (pooling / resize window programs)
  EINSUM,               // describeEinsumContract
  TRIANGULAR_SOLVE,     // describeTriangularSolveContract
  DENSE_RECURRENCE,     // describeDenseRecurrenceContract
  COMPACTION,           // describeCoordinateCompactionContract
  SCATTER_UPDATE,       // describeScatterUpdateTadFold
  OPTIMIZER_UPDATER,    // describeOptimizerUpdater
  RANDOM_GENERATION,    // describeRandomGenerationProgram
  SCATTER_INDEX,        // scatterIndexProgramOf (an index-tensor IndexMovement SCATTER)
  LINALG,               // describeLinalgContract (LinalgTemplates.h carried programs; LINALG/1 for a delegation vendor)
  CTC,                  // describeCtcContract (CtcLatticeTemplates.h carried programs; CTC/1 for a delegation vendor)
  SPATIAL_TRANSFORM,    // describeSpatialTransformerContract (SpatialTransformStageHooks.h family stages; SPATIAL_TRANSFORM/1 for a delegation vendor)
  KV_CACHE_UPDATE,      // describeKvCacheUpdate (KvCachePositionTemplates.h admitKvCacheUpdate)
  KV_SCATTER,           // describeKvScatter (KvCachePositionTemplates.h admitKvScatter)
  KV_SCATTER_DYNAMIC,   // describeKvScatterDynamic (KvCacheStageHooks.h, writes in-place-written inputs)
  VISION_EMBEDDING_MERGE,  // describeVisionEmbeddingMerge (VisionEmbeddingMergeStageHooks.h)
  TAD_SLOT_MOVE,         // TadSlotMoveStageHooks.h: snapshot, then owner-computes scatter
  INDEPENDENT_COPY,      // IndependentCopyStageHooks.h: one typed domain per input/output pair
  PAGED_KV_APPEND,       // PagedKvAppendStageHooks.h: one key output and one value-pool input write
  ROW_GRAPH,             // describeRowGraphNodes (ADR-0156 composite row program): every RowGraph node runs its own
                         // row's central program as a staged part (matmulParts / matmulCombines / matmulLoops)
};

inline constexpr int kRowProgramKindCount = static_cast<int>(RowProgramKind::ROW_GRAPH) + 1;

// THE predicate of the staged machinery (RowDispatch::matmulParts, matmulCombines, matmulLoops): the kinds whose
// dispatch may run as parts and combines instead of a program of its own. MATMUL stages matmul_bp, xw_plus_b_bp and
// an operand list (batched_gemm); ROW_GRAPH stages every RowGraph composite (ADR-0156). A staged site asks
// `stagesAsMatmul(d.kind) && !d.matmulParts.empty()`; a site that reads ONE contraction's own contract (d.matmul,
// matmulAddressing, matmulProgram, a GEMM part's kind) asks `kind == RowProgramKind::MATMUL` instead.
inline bool stagesAsMatmul(RowProgramKind kind) {
  return kind == RowProgramKind::MATMUL || kind == RowProgramKind::ROW_GRAPH;
}

const char* rowProgramKindName(RowProgramKind kind);

// A MATMUL dispatch's element addressing, decided once from its layout
// (matmulMatrix for counted-axis / bias / composite rows, the batched
// presentation of the contract's transposes otherwise): the coordinate of
// every operand and output axis as a digit of one of the product's
// components. An output position p decomposes as batch = p / (m * n),
// mi = (p / n) % m, ni = p % n; the K position is the fold position. A dim's
// coordinate is (component / divisor) % extent, or `at` for a ZERO dim.
struct MatmulDim {
  enum Component : int8_t { ZERO = -1, BATCH = 0, M = 1, K = 2, N = 3 };
  Component component = ZERO;
  LongType divisor = 1;
  LongType extent = 1;
  // A ZERO axis reads this fixed coordinate (0 for an ordinary broadcast axis;
  // a per-pair operand-list scalar reads element `pair`).
  LongType at = 0;
};
struct MatmulAddressing {
  std::string reason;
  LongType batch = 1, m = 1, k = 0, n = 1;
  // Kernel input index and per-axis map of each role: the left operand, the
  // leftPrologue's parameters (read at k), every right operand (primary
  // GEMM's first), the epilogue parameters (read at the output's N column).
  // A staged matmul program's part (RowDispatch::matmulParts, below) may
  // name a plan-owned scratch ordinal instead of a real `slot.inputs` index
  // for `leftInput` / an entry of `rightInputs` / `paramInputs`, using the
  // EXTENDED-INDEX encoding matmulOperandIsScratch/matmulScratchOrdinal/
  // matmulScratchEncode define below (full rationale there): index >= the
  // parent's real `slot.inputs.size()` is scratch ordinal
  // `index - realCount`; every index < realCount, and -1 ("unset"), keep
  // the meaning every existing reader of this struct already gives them.
  int leftInput = -1;
  std::vector<MatmulDim> left;
  std::vector<int> paramInputs;
  std::vector<std::vector<MatmulDim>> params;
  std::vector<int> rightInputs;
  std::vector<std::vector<MatmulDim>> rights;
  bool epilogueParams = false;
  std::vector<MatmulDim> output;
  // -1 (default): this part writes the parent row's real declared output at
  // `stage.part`, exactly as every matmulParts entry always has. >= 0: a
  // plan-owned scratch ordinal this part's own GEMM result feeds instead --
  // a later part's leftInput/rightInputs/paramInputs, or a
  // RowDispatch::matmulCombines stage, reads it from there. Never the
  // dual encoding `leftInput` above uses: an output-bound scratch ordinal
  // is always non-negative here, since -1 already means "real output" for
  // every part today and there is no second sentinel to reserve.
  int outputScratch = -1;
  // -1 (default): when outputScratch is also -1, this part writes the
  // parent row's real declared output at `stage.part` -- every
  // matmulBackwardPair/matmulComposedReducePair/operand-list part today,
  // where part count always equals real output count, so the two indices
  // never need to differ. A staged PEFT/second-order row whose part count
  // does NOT equal its real output count (lora_matmul_bp: 5+ GEMM parts,
  // only 4 real outputs) sets this to the real `slot.outputs` index this
  // part writes directly, instead of relying on stage.part; ignored when
  // outputScratch >= 0 (the part writes scratch, not a real output, so no
  // real-output index applies, and RowDispatchTemplates.h's emitMemberStage
  // never dereferences wiring.outputs.at(stage.part) for it -- `stage.part`
  // is only ever a part ordinal there, which can legitimately exceed the
  // real output count for a staged row).
  int outputIndex = -1;
  // ADR-0205: -1 (default) means the part writes the whole output, as every
  // existing part performs. >= 0: the axis of the parent real output this
  // part's result is a slice of, written at the device-held INT64 ordinal in
  // scratch ordinal `outputSliceOrdinal` (never resolved on the host).
  int outputSliceAxis = -1;
  int outputSliceOrdinal = -1;
  bool supported() const { return reason.empty(); }
};

// MatmulAddressing::leftInput / an entry of rightInputs or paramInputs names
// a plan-owned scratch operand instead of a real parent `slot.inputs` index
// with this encoding -- an EXTENDED index, never a negative sentinel:
// RowDispatch.cpp's dispatchContractSignature (and every other pre-existing
// reader of these three fields) indexes `d.slot.inputs` with `.at()` and
// reads `.type`/`.quantFormat` off the result, so a scratch-bound role's
// part keeps every one of those reads valid by also APPENDING one synthetic,
// dense (C-contiguous, no view) SlotOperand to its own `slot.inputs` per
// scratch ordinal it reads (matmulScratchOperand below) -- the part's own
// `slot.inputs` is never just `parent.inputs` unchanged once it reads
// scratch. `realCount` is always the PARENT dispatch's real
// `slot.inputs.size()` (every part's synthetic entries start right after
// it): ordinal s (s >= 0) encodes as `realCount + s`, so index < realCount
// is never scratch and the existing >= 0 / -1 meanings of these three
// fields are otherwise unchanged. The ordinal space this indexes is
// RowDispatch::matmulScratchElements (ADR-0139: the composed row's own
// plan-owned scratch, sized once at describe-time, allocated once per
// compiled kernel by the lane's generic KernelStages::scratch mechanism --
// the same primitive EINSUM's own staged intermediates already use,
// RowDispatchStages.cpp's EINSUM family stage -- and reused by every part,
// combine and replay that touches it; never a per-call allocation, never a
// sync API, never a per-lane definition).
inline bool matmulOperandIsScratch(int index, size_t realCount) { return index >= static_cast<int>(realCount); }
inline int matmulScratchOrdinal(int index, size_t realCount) { return index - static_cast<int>(realCount); }
inline int matmulScratchEncode(int ordinal, size_t realCount) { return static_cast<int>(realCount) + ordinal; }

// ADR-0156 v3: a NODE operand whose producer is bound to one of the row's
// own real outputs (RowGraphWalk.h resolves that producer's result either
// way; RowGraph.h's RowValue::Kind::NODE doc) reads that real output
// directly, never a scratch mirror kept only so a later node could name it
// -- there is no "a node writing a real output holds a scratch ordinal too"
// rule to add. Encoded one tier PAST every genuine scratch ordinal
// (matmulOperandIsScratch's own range, `realCount` to `realCount +
// scratchCount`), so EVERY existing `index >= realCount` reader must check
// this FIRST: unlike matmulOperandIsScratch, a real-output role is never
// scratch-bound, and `matmulScratchOrdinal` would otherwise silently decode
// it as an out-of-range ordinal. `realCount` is the same parent real-input
// count every sibling helper above takes; `scratchCount` is that SAME row's
// own scratch-ordinal count (RowDispatch::matmulScratchTypes.size(), or
// MemberWiring::parentScratchCount once a staged part's own recursive
// emission has no other way back to its parent composite row --
// RowDispatchTemplates.h).
inline bool matmulOperandIsRealOutput(int index, size_t realCount, size_t scratchCount) {
  return index >= static_cast<int>(realCount + scratchCount);
}
inline int matmulRealOutputIndex(int index, size_t realCount, size_t scratchCount) {
  return index - static_cast<int>(realCount + scratchCount);
}
inline int matmulRealOutputEncode(int outputIndex, size_t realCount, size_t scratchCount) {
  return static_cast<int>(realCount + scratchCount) + outputIndex;
}

// MatmulAddressing::outputScratch and MatmulScratchCombine's own `left`/
// `right`/`output` fields are never read by anything outside this header
// and RowDispatchStages.cpp/RowDispatchTemplates.h (unlike leftInput/
// rightInputs/paramInputs above, nothing in RowDispatch.cpp dereferences
// them), so they use the plain negative-sentinel encoding directly: <= -2
// is a scratch ordinal (matmulCombineScratchOrdinal), -1 is "real output at
// stage.part" (outputScratch only) or never valid (a combine always writes
// somewhere), >= 0 is a real `slot.outputs` index.
inline bool matmulCombineWritesScratch(int output) { return output <= -2; }
inline int matmulCombineScratchOrdinal(int output) { return -output - 2; }
inline int matmulCombineScratchEncode(int ordinal) { return -ordinal - 2; }

// The synthetic, dense (C-contiguous, `order='c'`, no quantization) operand
// a scratch-bound role's part appends to its own `slot.inputs` so every
// pre-existing `.at(index)` read of that vector (RowDispatch.cpp's
// dispatchContractSignature, this header's own dtype lookups) stays a real,
// in-bounds SlotOperand instead of needing its own scratch-aware branch:
// the operand's type is `type` -- the producing row call's own result type
// (describeRowGraph), exactly as native materializes that intermediate.
// The backing buffer holds that SAME type (KernelScratch{elements,
// matmulScratchTypes[ordinal]}, RowDispatchStages): intermediates are
// tensors, read and written at their own declared type exactly like a real
// tensor input/output, never widened or narrowed at the scratch boundary.
inline SlotOperand matmulScratchOperand(const std::vector<LongType>& shape, DataType type) {
  SlotOperand operand;
  operand.type = type;
  operand.shape = shape;
  operand.order = 'c';
  operand.strides.assign(shape.size(), 1);
  for (size_t axis = shape.size(); axis-- > 1;) {
    const LongType extent = shape[axis] > 1 ? shape[axis] : 1;
    operand.strides[axis - 1] = operand.strides[axis] * extent;
  }
  return operand;
}

// A staged matmul program's own combine between two scratch intermediates
// (RowDispatch::matmulCombines), run as its own KernelStage after the GEMM
// parts that produce its operands and before the GEMM part or combine that
// reads its result: the one non-GEMM step every staged PEFT row needs
// between two independent low-rank branches (loha's Hadamard product) or
// between a base GEMM and a scaled low-rank delta (lora/loha's final
// output = base + scaling * delta). Lowers through its own small ExprGraph
// (matmulCombineGraph below), evaluated the same declarative way
// MatmulProgram::epilogue already is -- never a per-lane definition, never a
// second math definition: `op`/`rightScale` are read from the row's own
// MatmulContract.h recipe, so the combine's meaning is stated once for every
// lane.
struct MatmulScratchCombine {
  // SCALE is the one op this struct still constructs (stagedRealInputCopy's
  // source-to-destination dense copy, RowDispatchSelect.cpp): kept as an enum
  // rather than a parallel struct/vector/stage-numbering scheme so
  // RowDispatchStages.cpp's existing matmulSequence/scratch-ordinal
  // bookkeeping (parts, then combines) covers it unchanged. ADD/MULTIPLY/
  // PERMUTE/DIVIDE/SQRT_ADD_EPS (lora/loha/lokr/dora/matmul_bp_bp's own
  // combine math) have no producer left now that those rows lower entirely
  // through describeRowGraph's generic row-call parts (ADR-0156 4a) instead.
  enum class Op : uint8_t { SCALE = 0 };
  Op op = Op::SCALE;
  // A scratch ordinal, UNLESS leftIsRealInput names this operand a real
  // `slot.inputs` ordinal instead (stagedRealInputCopy's real-input source).
  int left = 0;
  // Unused: SCALE, the only op left, reads only `left`.
  int right = 0;
  // SCALE computes left*rightScale and ignores `right`. 1.0 for a pure copy
  // (stagedRealInputCopy -- a reshape of its source into its destination, in
  // the source's own logical C order).
  double rightScale = 1.0;
  // The dual encoding MatmulAddressing::outputScratch documents above: >= 0
  // is a real `slot.outputs` index (the row's own declared output this
  // combine is the last writer of -- stagedRealInputCopy's destIsRealOutput);
  // <= -2 is a scratch ordinal (matmulScratchEncode) a later part or combine
  // still has to read.
  int output = -1;
  // This combine's own flat element count (both operands' and the output's
  // shape): KernelStage::rows for its own stage.
  LongType elements = 0;
  // false (default): `left` is a scratch ordinal, read through
  // lane.loadScratch exactly as the rest of this struct's doc describes.
  // true: `left` is instead a real `slot.inputs` ordinal
  // (stagedRealInputCopy's sourceIsRealInput), read through `io.read` at the
  // same coordinate a scratch read would have used.
  bool leftIsRealInput = false;
};

// The ExprGraph a staged matmul combine's own KernelStage evaluates
// (RowDispatchTemplates.h's emitMatmulScratchCombine): INPUT(0) is `left`,
// the combine's only operand now that SCALE is the one op left (ADD/
// MULTIPLY/PERMUTE/DIVIDE/SQRT_ADD_EPS have no remaining producer).
// Declarative and lane-agnostic, the same way MatmulProgram::epilogue or
// EinsumTemplates.h's einsumSumGraph() are -- every lane reaches it through
// the one shared e.map(graph, {...}, {}) walk, never a per-lane hand path.
inline ExprGraph matmulCombineGraph(MatmulScratchCombine::Op op, double rightScale) {
  return exprGraphOf([=](ExprGraph& g) {
    const Expr left = g.input(0);
    return rightScale == 1.0 ? left : left * g.c(rightScale);
  });
}

// vision_embedding_merge's admission result (VisionEmbeddingMergeStageHooks.h):
// seqLen/visionTokens/targetTokenId are all read fresh from d.slot on every
// admission/emission call, the same way KvCacheStageHooks.h's family hooks
// re-read cachePos/startPosition instead of trusting a snapshot here -- this
// struct carries only the describer's success/failure, nothing else.
struct VisionEmbeddingMergeProgram {
  std::string reason;
  bool ok() const { return reason.empty(); }
};

// The decision for one slot. Exactly the member named by `kind` is
// meaningful; every other member records why it does not describe the slot
// (its reason / rejection / error names the dispatch's kind), so no member
// ever reads as a supported default. compute / storage / scalars are the
// program's whole type binding: the lane receives them through its one
// bindTypes call and derives nothing else.
struct RowDispatch {
  SlotDescriptor slot;
  const KernelSpec* row = nullptr;
  RowProgramKind kind = RowProgramKind::NATIVE;
  // ADR-0204 (a): a SCATTER_INDEX dispatch whose movement does not come from
  // `row` -- a RowGraph KEYED_FOLD node lowered as the segment-SUM program
  // with SegmentKeyDomain::DROP_OUTSIDE. dispatchScatterIndexProgram reads
  // this instead of row->indexMovement; null for every other dispatch.
  const IndexMovement* movementOverride = nullptr;
  // The row a MAP program's invocation runs (map.invocation.spec): `row`
  // itself, or a row the dispatcher composed for this slot -- a fused
  // elementwise chain's members, or `row` with every INPUT_SHIFTED leaf
  // rewritten to an extra INPUT. A composed row is interned
  // (internProgramSpec), so a RowDispatch copies freely and the pointer
  // stays valid for the process.
  const KernelSpec* programSpec = nullptr;
  // INPUT_SHIFTED resolution: MAP input slot.inputs.size() + j reads tensor
  // input shiftedReads[j].first with its last-axis coordinate replaced by
  // (own + shiftedReads[j].second) mod extent. emitDispatch binds that read
  // as the extra input's stream; no lane maps INPUT_SHIFTED.
  std::vector<std::pair<int, LongType>> shiftedReads;

  // Why the row runs NATIVE: the row has no primitive program, the slot
  // has no row, or the describer declined this slot. Empty otherwise.
  std::string nativeReason;
  // The program family whose describer declined this slot: finishDispatch demotes the dispatch to NATIVE and names
  // this family at the head of nativeReason. NATIVE when no describer declined -- the row has no program, the slot
  // has no row, or the dispatch has a program. The census reads it to tell an op contract that refused the call
  // (OP_CONTRACT) from a row dispatch that found no program (ROW_DISPATCH) without reading nativeReason's text.
  RowProgramKind declinedFamily = RowProgramKind::NATIVE;

  // The type the program's expressions and folds run in (the contract's
  // accumulator / the MAP invocation's compute type).
  DataType compute = DataType::UNKNOWN;
  // The storage output 0 rounds to once (the contract's output type / the
  // MAP invocation's storage).
  DataType storage = DataType::UNKNOWN;
  // Every SCALAR_PARAM value the program binds, in ordinal order.
  std::vector<double> scalars;
  // Every SCALAR_INTEGRAL value the program binds, in ordinal order: the call's exact INT64 extents and arguments
  // (KernelExprInvocation::integralScalars), never rounded and never part of the program's identity.
  std::vector<LongType> integralScalars;
  // Where each SCALAR_INTEGRAL value comes from, in ordinal order (ruling 4551550c): the recipe, never the value, so
  // every refresh of the dispatch's SHAPE_TABLE recomputes it from that execution's own iArgs
  // (integralScalarSourceValue). The values ride as the table's argument words after shapeTableIArgs'
  // (shapeTableArgumentCount); a dispatch with a source carries a SHAPE_TABLE. Empty for every other program.
  struct IntegralScalarSource {
    ExprOp op = ExprOp::INPUT_EXTENT;  // INPUT_EXTENT or ARG_PARAM
    int32_t ordinal = -1;              // the tensor input, or the argument k
    int32_t selector = 0;              // INPUT_EXTENT: exprInputExtentSelector; ARG_PARAM: its ExprArgSource
    // ARG_PARAM over an iArg: the row's declared native default for a call that omits it (KernelSpec::iArgDefaults).
    bool hasDefault = false;
    LongType defaultValue = 0;
    // ARG_PARAM over an iArg that nothing but this value reads (ruling 4551550c condition 1): its value leaves
    // artifact identity (CompilationIArgRule::valueIArgs). False for every other source.
    bool valueOnly = false;
    // A composite's (ROW_GRAPH) source hoisted from its row-call part `part` (ruling a6ef380a). Its value is that
    // part's, read against matmulParts[part].slot. -1 for a source of the dispatch itself.
    int32_t part = -1;
  };
  std::vector<IntegralScalarSource> integralScalarSources;

  // The RUNTIME_STATE operands the program reads (a drawing row: one UINT32
  // [4] operand, root lo/hi then node lo/hi; contents from runtimeStateBytes,
  // section 2b). Appended to DispatchKernel::inputs after the slot's tensor
  // inputs and read through the normal loadTensor; the plan refreshes them
  // before every execution or replay and never keys a plan on them.
  std::vector<SlotOperand> runtimeState;
  // What each runtimeState operand holds, one per operand.
  std::vector<RuntimeStateContent> runtimeStateContents;
  // The device's kernel status record (execution/KernelStatusRecord.h) the
  // program claims when it refuses an out-of-range request: kernelStatusCode
  // is its producer code, 0 (KERNEL_STATUS_OK) when it records nothing, and
  // kernelStatus the INT32 [KERNEL_STATUS_WORDS] STATUS_RECORD operand,
  // appended to DispatchKernel::inputs after runtimeState
  // (DispatchKernel::statusRecordInput). Set by appendKernelStatusRecord, and
  // only for a lane that binds device memory (dispatchRecordsKernelStatus): a
  // host-memory lane's request is refused by the host guard before the
  // segment runs, so its dispatch carries none. Binding-only: no IArg, no
  // refresh and no part of any key (ADR-0194 section 6b).
  SlotOperand kernelStatus;
  int32_t kernelStatusCode = 0;
  // The iArg ordinals the program reads as sizes from its SHAPE_TABLE's
  // size-argument words (ADR-0194; RuntimeShapeTable.h), in word order. Set
  // before appendRuntimeShapeTable; compilationSlotDescriptor canonicalizes
  // their values, so artifact identity holds none of them.
  std::vector<int> shapeTableIArgs;
  // ADR-0194 section 7 amendment (ruling 80608be6): a positions MAP that reads every extent it walks from its
  // SHAPE_TABLE: its row count (the positions stage's rowExtents over output 0, programStages), each output's
  // position and each positional read's coordinates (bindMapStreams). Set by describeRuntimeState only for a device
  // that declares DeviceProfile::mapExtentsFromShapeTable and a MAP whose every read a per-axis map states
  // (kernelExprReadAxes). False for every other dispatch, whose kernel text is unchanged.
  bool mapReadsShapeTableExtents = false;
  // The random draws one execution of the dispatch consumes (output 0's
  // elements; PermutationPlan::steps() for a permutation row;
  // kTokenSampleContextSteps for a CONTEXT_ROOT token sample), so the plan
  // layer advances the bound RandomGenerator after each execution
  // (advanceRuntimeState). 0 for every program that draws nothing.
  LongType randomDrawCount = 0;
  // Where a drawing dispatch's generator comes from, decided once here so no
  // lane calls a random describer: the row's seed IArg
  // (describeRandomSeedArgument), its stream source
  // (describeRandomStreamSource), and their resolution for this slot's
  // iArgs -- LIVE: the plan-bound generator as it is; RESET: the plan-bound
  // generator reset from the seed IArg (applyRandomSeedArgument, persists);
  // DERIVED: RandomGenerator(stream.rootSeed, seed != 0 ? seed : the live
  // node state), never the plan-bound generator itself. NONE: no draw.
  enum class RandomStateSource : uint8_t { NONE = 0, LIVE, RESET, DERIVED };
  RandomStateSource randomStateSource = RandomStateSource::NONE;
  RandomSeedArgument randomSeedArgument;
  RandomStreamSource randomStreamSource;
  // The seed IArg's value for this slot (0: absent or unseeded).
  int64_t randomSeedValue = 0;

  KernelExprMapPlan map;
  // CAST (describeCast, RowDispatchSelect.cpp): output k forwards input
  // castPairs[k].source through castPairs[k].program, each pair independently
  // of every other (its own storage types and shape). One pair for a
  // forwarding row (identity, cast, assign, fill_as's donor form); one per
  // output for a variadic passthrough (identity_n). The source is recorded
  // here, never re-derived from the row, so every consumer reads the operand
  // the describer chose.
  struct CastPair {
    int source = -1;
    CastProgram program;
  };
  std::vector<CastPair> castPairs;
  ReduceContract reduce;
  // One contract per output of a multi-output REDUCTION row (moments-style
  // reduceOutputRows); {reduce} for an ordinary reduction.
  std::vector<ReduceContract> reduceOutputs;
  ReduceProgram reduceProgram;
  NormContract norm;
  NormProgram normProgram;
  LossReductionContract loss;
  LossReductionProgram lossProgram;
  MatmulContract matmul;
  MatmulProgram matmulProgram;
  OrderContract order;
  AttentionContract attention;
  RecurrentScanContract recurrentScan;
  ScanContract scan;
  ArithmeticSequenceContract arithmeticSequence;
  RotationContract rotation;
  PositionBiasContract positionBias;
  LayoutContract layout;
  OneHotContract oneHot;
  EyeContract eye;
  SequenceMaskContract sequenceMask;
  LinspaceContract linspace;
  ShapeMetadataContract shapeMetadata;
  BroadcastShapeContract broadcastShape;
  ReductionShapeContract reductionShape;
  DtypeLimitContract dtypeLimit;
  FillContract fill;
  ScalarFillContract scalarFill;
  TokenFilterContract tokenFilter;
  TokenSamplerContract tokenSampler;
  AttentionBpContract attentionBp;
  ConvolutionContract convolution;
  WindowInvocation window;
  EinsumContract einsum;
  TriangularSolveContract triangularSolve;
  DenseRecurrenceContract denseRecurrence;
  LinalgContract linalg;
  CtcContract ctc;
  // SPATIAL_TRANSFORM only: roles, extents and storage (no bound arrays).
  SpatialTransformerContract spatialTransformer;
  CoordinateCompactionContract compaction;
  ScatterUpdateTadFold scatterUpdate;
  OptimizerUpdaterContract optimizerUpdater;
  // KV_CACHE_UPDATE / KV_SCATTER's static per-copy/per-call-shape facts
  // (KvCachePositionTemplates.h). startPosition/cachePos are kept here only
  // for describeKvCacheUpdate/describeKvScatter's one-time, representative
  // admission check; KvCacheStageHooks.h's family hooks read the live value
  // fresh from d.slot.iArgs on every call instead (see that header's
  // top-of-file comment for why).
  KvCacheUpdateProgram kvCacheUpdate;
  KvScatterProgram kvScatter;
  KvScatterDynamicProgram kvScatterDynamic;
  PagedKvAppendProgram pagedKvAppend;
  VisionEmbeddingMergeProgram visionEmbeddingMerge;
  RandomGenerationProgram randomGeneration;
  // RANDOM_GENERATION's two row-local stream programs (the custom dropout
  // family; fused_bias_dropout_residual's stochastic stage), selected by
  // isDropoutFamilyRow / StochasticBiasSumProgram::applyDropout.
  DropoutFamilyProgram dropout;
  StochasticBiasSumProgram stochasticBiasSum;
  // MATMUL's layout decisions, computed once from the slot's operand shapes
  // (the dispatcher is their only caller): the batched strides
  // (describeMatmulLayout), the single [M,K]x[K,N] presentation
  // (describeMatmulMatrixLayout) and the counted-axis decomposition
  // (describeMatmulContractionLayout). The one the program needs gates
  // admission; the others carry their own reason.
  MatmulLayout matmulStrides;
  MatmulMatrixLayout matmulMatrix;
  MatmulContractionLayout matmulContraction;
  // The element addressing the central emission walks (derived from the
  // gating layout above); its reason names why none exists.
  MatmulAddressing matmulAddressing;
  // A KernelSpec::matmulBackwardPair row (matmul_bp): one forward-GEMM
  // dispatch per independent CONTRACT result -- dispatchSlot over
  // describeMatmulBackwardProgram's synthetic "matmul" slots, rebased onto
  // THIS slot's input numbering -- part p writing slot output p. Stage p
  // admits and emits matmulParts[p] unchanged. Empty otherwise; when
  // non-empty, matmul / matmulProgram / matmulAddressing carry why they do
  // not describe the slot.
  std::vector<RowDispatch> matmulParts;
  // A staged matmul program's own combine stages (lora/loha's PEFT rows,
  // matmul_bp_bp): each its own KernelStage (RowDispatchStages.cpp numbers
  // them matmulParts.size() + c). When matmulSequence is empty, every combine
  // runs after every part, in declaration order -- the only order a plain
  // GEMM chain that folds once at the end needs (matmulBackwardPair /
  // matmulComposedReducePair rows today, and lora_matmul's single final
  // fold). A row whose combine's result feeds a LATER part (loha_matmul's
  // lohaDelta = prod1 * prod2 combine, read back by the lohaOutput part)
  // must set matmulSequence instead of relying on this default order.
  std::vector<MatmulScratchCombine> matmulCombines;
  // Elements-per-slot for every scratch ordinal matmulParts' addressing or
  // matmulCombines names (matmulOperandIsScratch / matmulScratchOrdinal):
  // RowDispatchStages.cpp declares one KernelStages::scratch entry per
  // ordinal, typed matmulScratchTypes[ordinal] below (that ordinal's own
  // producing row call's result type -- intermediates are tensors, never a
  // single program-wide compute type), plan-owned and sized once at
  // describe-time (ADR-0139): no part or combine computes a shape this
  // vector does not already carry.
  std::vector<LongType> matmulScratchElements;
  // The dtype of each staged scratch ordinal: the result type of the row
  // call that produces it (describeRowGraph), exactly as native materializes
  // that call's NDArray. One entry per matmulScratchElements entry.
  std::vector<DataType> matmulScratchTypes;
  // Explicit execution order for a staged matmul program whose parts and
  // combines are NOT simply "every part, then every combine" (loha_matmul's
  // part3 reads lohaDelta, so it must run after the combine that produces
  // it, not before). Each entry is the same extended index RowDispatchStages
  // .cpp already assigns to KernelStage::part: a value < matmulParts.size()
  // names that part, matmulParts.size() + c names matmulCombines[c]. Empty
  // means the default order (RowDispatchStages.cpp's dispatchStages falls
  // back to emitting every part 0..matmulParts.size()-1 then every combine
  // 0..matmulCombines.size()-1, its pre-existing fixed order); when non-
  // empty it must name every part and every combine index exactly once.
  std::vector<int> matmulSequence;
  // As a staged part (ADR-0156 4a): the scratch ordinal this part's output 0
  // writes, for a part of any row kind (DispatchIO::write stores it there),
  // or -1. A GEMM part's MatmulAddressing::outputScratch and a REDUCE part's
  // ReduceContract::outputScratch are the same binding for those kinds.
  int partOutputScratch = -1;
  // As a staged row-call part of a multi-result RowGraph node (ADR-0184 D2):
  // the sink of each of its results 1..R-1, in result order -- result 0 keeps
  // partOutputScratch / matmulAddressing.outputIndex above. Each names
  // exactly one sink: the scratch ordinal the result writes, or the parent's
  // real output it writes. DispatchIO::write redirects output k through the
  // member's outputScratch[k], so every lane stores result k as it stores
  // result 0. Empty for every single-result part.
  struct PartResultSink {
    int scratch = -1;
    int realOutput = -1;
  };
  std::vector<PartResultSink> partMoreResultSinks;
  // As a staged part of any row kind: the parent role each of this part's own
  // operands reads, in the part's own operand order (its program indexes its
  // operands 0..k-1 and is never rewritten). An entry below the parent's real
  // input count is that real input. matmulScratchEncode(ordinal) is that
  // scratch. Empty for a GEMM or REDUCE part, which is rebased onto parent
  // numbering instead.
  std::vector<int> partInputRoles;
  // As a row-call part whose program reads SCALAR_INTEGRAL values (ruling a6ef380a): the index of its slot 0 among
  // its composite's SCALAR_INTEGRAL words. describeRowGraphNodes hoists each part's sources after every earlier
  // part's, and the part's stage reads at this base (PartArgumentScope). 0 for every other dispatch.
  size_t partArgumentBase = 0;
  // A staged matmul program's repeated step ranges (ADR-0184 decision 3, U7 rowgraph-loop): each a RowGraph
  // LOOP node's body, `count` steps of matmulExecutionOrder(d) starting at position `first`, run `trips`
  // times (a plan-time count). dispatchStages states each as a KernelStages::loops range -- a step is one
  // stage -- and declines it on a lane whose traits run no stage loops. Empty for a straight-line program.
  struct StageLoop {
    int first = 0;
    int count = 0;
    LongType trips = 0;
  };
  std::vector<StageLoop> matmulLoops;

  // A primitive program exists for this slot (a lane may still not
  // translate every primitive it reaches: admitDispatch answers that).
  bool hasProgram() const { return kind != RowProgramKind::NATIVE && nativeReason.empty(); }
  // No ExprGraph, fold or value conversion runs in a pure storage transport:
  // an INDEPENDENT_COPY, or a CAST whose every pair forwards its input at the
  // input's own storage type (CastStep::IDENTITY -- identity, identity_n,
  // same-type assign, an equal-width bitcast over one storage view). Such a
  // region moves elements and never computes, so a lane is asked only whether
  // it holds the storage, never whether it computes in it.
  bool storageOnly() const {
    if (kind == RowProgramKind::INDEPENDENT_COPY) return true;
    if (kind != RowProgramKind::CAST || castPairs.empty()) return false;
    for (const CastPair& pair : castPairs)
      if (pair.program.step != CastStep::IDENTITY) return false;
    return true;
  }
};

// Central, resolved semantic region. Input/output indices are member-local;
// attributes contain resolved semantics (not raw iArgs interpreted by a lane).
// Empty semantic + reason means the family still needs a central projection.
struct DispatchProgramMetadata {
  std::string semantic;
  std::string reason;
  std::vector<int> inputs;
  std::vector<int> outputs;
  std::vector<ProgramAttribute> attributes;
  std::vector<ContractSignature> contracts;
  // ADR-0159 G6: true when `inputs` (resp. `outputs`)
  // is a per-call varying arity (LAYOUT/1's CONCAT: N data inputs;
  // SPLIT/SPLIT_V/UNSTACK: N outputs). dispatchProgramMetadata's shared
  // per-operand shape/strides/order/storage attribute projection is skipped
  // on the variadic side -- a vendor mapping cannot declare a fixed
  // attribute name per index when the index count varies per call, and a
  // mapping matching this region sets the mirrored ProgramApiMapping flags
  // (variadicOperands/variadicResults) so resolution binds every actual
  // operand/result in call order instead of through a registered ordinal
  // permutation. Every other region (fixed arity) leaves both false and is
  // unaffected.
  bool variadicInputs = false;
  bool variadicOutputs = false;
};
DispatchProgramMetadata dispatchProgramMetadata(const RowDispatch& dispatch);

// CAST/1 (ADR-0141): the one-tensor-stream, body-less dtype-conversion region
// dispatchProgramMetadata's RowProgramKind::CAST case projects from a
// one-pair d.castPairs (CastProgram: step/from/to and the forwarded input
// describeCast in RowDispatchSelect.cpp recorded) -- same shape on both sides
// (describeCast's own kernelExprCopyRead proved it), so this region carries
// no placement/broadcast attributes at all, unlike ELEMENTWISE_BINARY/1.
// castDelegateMapping declares a vendor's (from, to) pair; decodeCastRegion
// recovers it from a resolved call for the vendor primitive's own
// capability()/run(). A several-pair CAST (identity_n) projects CAST_PAIRS/1:
// variadic inputs and outputs, output k forwarding inputs[k], with one
// cast_step/cast_from/cast_to entry per pair.
// castBoundCompute is the type every CAST pair's lane holds an output value in
// (describeCast's and castDelegateMapping's one rule).
DataType castBoundCompute(DataType output);
bool projectCastRegion(const RowDispatch& d, DispatchProgramMetadata& result);
ProgramApiMapping castDelegateMapping(const char* api, const char* entry, int revision, DataType from, DataType to);
struct CastRegionCall {
  DataType from = DataType::UNKNOWN;
  DataType to = DataType::UNKNOWN;
  std::string reason;
  bool ok() const { return reason.empty(); }
};
CastRegionCall decodeCastRegion(const ResolvedProgramCall& call);

// Reusable primitive-region resolution uses the SAME mappings and resolver,
// with canonical boundary descriptors, not a second op registry. Region-local
// input/result ordinals refer to these descriptors, not to a NativeSlot.
// A mapping's accuracy facts never decline it (NumericsPermission.h).
// ADR-0159 §3w: when no mapping matches the region exactly, resolution retries ONE widened view of it (the
// exact-widening boundary adapter) and records it on ResolvedProgramCall::widening; a CONTRACT_EPILOGUE/1
// region whose epilogue rounds to a narrower storage resolves as its bare contraction plus a central
// storage-precision epilogue.
bool resolveProgramRegionMapping(const DispatchProgramMetadata& region, DataType compute, DataType storage,
    const DeviceProfile& device, const std::vector<SlotOperand>& inputs, const std::vector<SlotOperand>& outputs,
    const std::vector<ProgramApiMapping>& mappings, ResolvedProgramCall& call, std::string& rejection);
// ADR-0159 §3w, the native-semantics proof for a non-contraction region: true iff computing `region` at
// `wide` (each `storage` operand converted exactly into it, compute `compute` where it was `storage`) and
// narrowing once back to `storage` is bit-identical to native at `storage`; otherwise false with `why`.
// `nanPassthroughInput`: the REGION input position whose element native returns unchanged where the result
// is NaN (a select whose other branch and bounds are never NaN), so the narrowed result takes that element's
// bits there; -1 when no such input exists. One definition for every vendor (a fact about native, not about a
// vendor).
bool regionExactUnderWidening(const DispatchProgramMetadata& region, DataType storage, DataType wide,
                              DataType compute, int& nanPassthroughInput, std::string& why);
bool resolveContractRegions(const RowDispatch& dispatch, const std::vector<ProgramApiMapping>& mappings,
                            std::vector<ResolvedProgramCall>& calls, std::string& rejection);
ContractSignature dispatchContractSignature(const RowDispatch& dispatch, size_t right = 0,
                                             bool accumulatorResult = true);

// Public ProgramAttribute builders (ADR-0155 Section 1, item G): the exact
// builders this file's own windowRegionMapping / denseContractMapping /
// reduceRegionMapping / elementwiseRegionMapping / dispatchProgramMetadata
// already use internally (RowDispatch.cpp's anonymous-namespace ints/text/
// reals), exposed under non-colliding names so another region-projection
// file building its own DispatchProgramMetadata/ProgramApiMapping attributes
// (ElementwiseBinaryRegion.cpp's ELEMENTWISE_BINARY/1, a future NORM/1) has
// exactly one implementation to call instead of a per-file copy.
ProgramAttribute programInts(const std::string& name, std::vector<LongType> values);
ProgramAttribute programText(const std::string& name, const std::string& value);
ProgramAttribute programReals(const std::string& name, const std::vector<double>& values);

// ── Central region vocabulary every mapping lane reads ──────────────────────
// The policy literals dispatchProgramMetadata publishes for POOL/1 and
// CONVOLUTION/1. A lane mapping pins a region against these exact constants,
// never a copied literal, so a policy revision ("/2") re-keys every mapping in
// this one place instead of silently unmatching a lane's stale copy.
inline constexpr const char* kWindowPoolAssociationPolicy = "ascending_spatial_taps_accumulator_type_round_once/2";
inline constexpr const char* kWindowMaxPolicy = "strict_greater_first_tie_nan_never_wins_start_corner_if_all_nan/1";
// Native's max-pool rule (ADR-0182; helpers/max_fold_seed.h WindowMaxFold): the first in-range tap seeds the fold,
// the first NaN wins with its own bits, a strictly greater tap replaces, a tie keeps the earlier tap (so -0 / +0 go
// by position) and a window wholly in the padding writes +0. dispatchProgramMetadata projects it for every floating
// max pool and for an integer max pool whose windows can be empty (windowMaxPolicyOf). A mapping states it only when
// its translator folds exactly this rule (WindowRegionTuple::maxPolicy; OpenVINO folds it over windowTapPlan).
inline constexpr const char* kWindowMaxNanFirstPolicy =
    "first_tap_seed_nan_first_strict_greater_first_tie_empty_window_zero/1";
inline constexpr const char* kWindowGradientPolicy = "output_gather_ascending_windows_one_store_no_atomics/1";
inline constexpr const char* kConvolutionAssociationPolicy = "native_convolution_expansion_contract_and_col2im/1";
inline constexpr const char* kConvolutionRoundingPolicy = "contract_accumulator_then_authored_epilogue_storage/1";
inline constexpr const char* kConvolutionPaddingValuePolicy = "zero/1";
// REDUCE/1's own policy literals (dispatchProgramMetadata): `association`
// states native's fold order -- one element at a time, in the data's own
// iteration order, with no reassociation -- so a mapping that reproduces it
// bit-exactly may constrain against it; one that does not (a vendor
// primitive free to reduce in its own order) projects it through instead and
// is held only to a summation-order error bound, the REDUCE analogue of
// MatmulContractionBound. The three NaN policies state which NaN rule a monoid
// follows (ReduceContract.h's LibraryNanRule): SUM/PROD propagate a NaN element
// into the whole result (`kReduceNanPropagatesPolicy`, plain `acc op m`,
// order-independent); native MAX/MIN/ARGMAX/ARGMIN are
// `kReduceNanFirstExactPolicy` (ADR-0182: the first NaN wins with its exact
// bits / its position), including a pass-0 stabilizer MAX (ADR-0182 D-V3: the
// describer projects the monoid's text); `kReduceNanSkipsToIdentityPolicy`
// remains the text for a row whose rule is the skip rule (a vendor primitive).
inline constexpr const char* kReduceSequentialFoldPolicy =
    "native_sequential_single_pass_fold_storage_round_each_step/1";
inline constexpr const char* kReduceNanPropagatesPolicy = "nan_propagates/1";
inline constexpr const char* kReduceNanFirstExactPolicy = "first_nan_exact_bits_strict_tie_lowest_position/1";
inline constexpr const char* kReduceNanSkipsToIdentityPolicy =
    "skip_nan_to_identity_first_extreme_tie_lowest_position/1";

// One legal POOL/1 or CONVOLUTION/1 tuple a translating lane implements: the
// expansion, the API entry, the region arity, and for a pool its
// forward/backward and average divisor rule. `rank` 0 projects the spatial
// rank; otherwise the tuple pins that rank and unit dilations (an API with no
// dilation attribute). `dilation` (WindowDilation, below) states the same
// unit-dilation-only fact independently of `rank`: a rank-0 tuple whose API
// also has no dilation attribute (or is only proven for unit dilation) sets
// `dilation = WindowDilation::UNIT` instead of pinning a rank it otherwise
// leaves open. No activation and no temporal history.
//
// `storage` / `compute` (ADR-0155 Section 1, windowRegionMapping dtype
// parameterization): the operand/result storage dtype and the arithmetic
// dtype a vendor primitive actually computes in, both defaulted to FLOAT32 so
// every existing FLOAT32-only tuple literal (poolDerived.cpp,
// OneDnnGraphKernelExprLane's appendOneDnnWindowMappings) keeps its exact
// current mapping unchanged. A POOL tuple's `compute` is NOT read (pooling ADR
// 0181 rule 2): windowRegionMapping derives a pool tuple's compute from
// `storage`, so no registrant can state a second compute type. Native folds
// every window sum, forward and backward, in AccT = AggregateType<T>
// (PoolingProgram::sumType(); f32 for HALF/BFLOAT16) in ascending tap/window
// order and rounds to storage once ("accumulator_type_round_once"); a vendor
// meets that inside its own lowering (oneDNN: f32 descriptors plus an ordered
// implementation; cuDNN: RESAMPLE_COMP_TYPE f32). The mapping matches the
// dispatch's bound compute type (bindTypes: narrow floats bind FLOAT32, every
// other type its own) and states the region's `compute_type` as
// PoolingProgram::accumulateType(): AccT for every backward and every average,
// the storage type for a max forward (a max fold rounds nothing, and a
// widening cast would canonicalize a NaN's bits). A DOUBLE/HALF/BFLOAT16 pool
// entry therefore registers with `compute` left at its default or equal to
// `storage`; either resolves.
// Explicit window dilation declaration (ADR-0159 resolving the "dilation
// implied by rank" gap): ANY leaves every dilation value unconstrained for
// the translator's own admission; UNIT declares that the api/entry this
// tuple maps implements (or is only safe to delegate for) unit dilation --
// enforced through the rank-independent `unit_dilation` attribute
// (dispatchProgramMetadata's window branch / windowRegionMapping below),
// never through `rank` and never through a vendor capability-string probe
// read at admission time. A rank>0 tuple is unit-dilation EITHER WAY (its
// exact all-1 `dilations` constraint already pins it, kept unchanged below);
// this field is what lets a rank-0 tuple -- which has no fixed-length
// `dilations` vector to constrain against, since `spatial_rank` itself is
// left for the translator to project -- still decline a non-unit dilation
// call instead of silently accepting (ACL's depthwise_conv2d/deconv2d) or
// silently dropping (a pooling primitive with no dilation parameter at all)
// one.
enum class WindowDilation : uint8_t { ANY = 0, UNIT = 1 };

struct WindowRegionTuple {
  ConvolutionExpansion expansion = ConvolutionExpansion::NONE;
  const char* entry = "";
  int inputs = 1;
  int outputs = 1;
  bool pool = false;
  bool average = false;
  bool backward = false;
  int rank = 0;
  int includePad = 0;
  DataType storage = DataType::FLOAT32;
  DataType compute = DataType::FLOAT32;
  // Mixed-precision / quantized tuples (an INT8 input with FLOAT32 weights, a
  // BFLOAT16 gradient with FLOAT32 weights, ...): the contract's per-role
  // `types` entries and the per-slot storage of each API operand, wherever they
  // differ from `storage`. UNKNOWN / an empty or short vector means `storage`,
  // so every caller that does not set them keeps its single-dtype tuple.
  DataType inputType = DataType::UNKNOWN;
  DataType weightType = DataType::UNKNOWN;
  DataType outputType = DataType::UNKNOWN;
  std::vector<DataType> inputStorages;
  std::vector<DataType> outputStorages;
  // Appended LAST (ADR-0159): every one of this tuple's ~57 existing positional
  // aggregate-init call sites stops before this field, so they all keep
  // constructing a default-initialized ANY tuple unchanged. A rank>0 tuple's
  // behaviour is bit-identical regardless of this field's value (see enum doc
  // above); only a rank-0 call site that explicitly sets `.dilation =
  // WindowDilation::UNIT` (via a named local, since C++ forbids mixing
  // positional and designated aggregate init) gains the new enforcement.
  WindowDilation dilation = WindowDilation::ANY;
  // The max-pool rule this tuple's entry realizes (a pool tuple's max_policy constraint). Appended LAST like
  // `dilation`: every positional call site keeps kWindowMaxPolicy, the seed composition, unchanged. A tuple whose
  // translator folds native's rule names kWindowMaxNanFirstPolicy through a named local.
  const char* maxPolicy = kWindowMaxPolicy;
};
// The complete mapping of `tuple` on `api` (revision 1): every semantic the
// API implements exactly is a constraint, every other region attribute is
// projected for the translator, an average pool's divisor rule is the
// exclude_pad literal. `tuple.storage` / `tuple.compute` replace the old
// FLOAT32-only literal (ADR-0155 Section 1); every existing FLOAT32 caller is
// a default-initialized no-op change.
ProgramApiMapping windowRegionMapping(const char* api, const WindowRegionTuple& tuple);

// The dense CONTRACT/1 mapping a vendor GEMM implements: `storage` x
// `storage` operands, FLOAT32 accumulation and result, the canonical
// [..., M, K] x [..., K, N] axes, the TILED_DOT order, a zero initial value,
// MATRIX_UNIT required. `abiAttributes` are the API's own literal attributes
// (its transpose flags); every mathematical fact is the shared constraint set.
ProgramApiMapping denseContractMapping(const char* api, const char* entry, int revision, DataType storage,
                                       std::vector<ProgramAttributeMap> abiAttributes);

// REDUCE/1's finalize shape (dispatchProgramMetadata): IDENTITY returns the
// accumulator unchanged (sum/max/min/prod); DIVIDE_BY_COUNT divides it by the
// reduced element count (mean) -- the one structural fact that tells
// reduce_mean apart from reduce_sum, since both fold the SUM monoid over a
// bare element. SQRT (ADR-0159 Section 5 G16, REDUCE pre-map extension)
// takes the accumulator's square root -- reduce_norm2's own finalize over a
// SQUARE pre-map (below), ReduceContract.h's NormFrobenius/NormP(2) math,
// never a separate pow(acc, 0.5) a vendor states some other way. OTHER is
// every other finalize (NormP's general pow, a legacy stats row's abs-combine
// divide, ...), which no reduceRegionMapping / reducePreMapRegionMapping
// entry below may claim.
enum class ReduceFinalizeShape : uint8_t { OTHER = 0, IDENTITY = 1, DIVIDE_BY_COUNT = 2, SQRT = 3 };

// REDUCE/1's pre-map shape (ADR-0159 Section 5 G16, REDUCE pre-map
// extension -- RowDispatch.cpp's classifyReducePreMap): the per-element
// transform `reduceRegionMapping` cannot express (it pins `reduce_map` bare)
// that a vendor single-primitive norm reduction (cuDNN's reduce_norm1/
// reduce_norm2, Accelerate's vDSP_svs/vDSP_sve) implements inside its OWN
// primitive, never as a separate elementwise pass before the fold. NONE is
// the bare per-element read `reduceRegionMapping` already covers (never
// claimed by `reducePreMapRegionMapping`, which is for a row the plain
// builder structurally excludes). ABS is |x| (reduce_norm1's map, a direct
// ExprOp::ABS over the one stream element, native's sd_abs applied once
// before the SUM fold). SQUARE is x*x (reduce_norm2/reduce_sqnorm's map, a
// single multiply of the SAME element read twice -- never pow(x, 2), exactly
// the idiom classifyUnaryMathDispatch's own square case states for
// ELEMENTWISE/1). OTHER is every other per-element map (reduce_logsumexp's
// exp, a legacy stats row's own combine, ...), which no
// reducePreMapRegionMapping entry below may claim.
enum class ReducePreMap : uint8_t { NONE = 0, ABS = 1, SQUARE = 2, OTHER = 3 };

// The dense REDUCE/1 mapping a vendor single-primitive reduction implements
// (ADR-0155): `storage` compute/storage/accumulator, exactly `monoid` folded
// over a bare (non-abs/non-squared) per-element map, with `finalize` the
// row's finalize shape -- a single-stream, single-pass, no-extra-accumulator
// row only. The NaN policy is pinned from `monoid` alone (every SUM/PROD
// mapping this builder makes propagates NaN; MAX/MIN skips to identity),
// since that rule is order-independent and therefore provable regardless of
// fold order. The association (fold-order) policy is NEVER pinned here: this
// builder is for a vendor primitive that reduces in its own order, so a row
// it maps is held to a summation-order error bound (floating SUM/PROD only;
// an integer/BOOL accumulator wraps exactly regardless of order and needs no
// bound), never bit-exactness -- a vendor that DOES prove native fold order
// needs its own mapping that constrains kReduceSequentialFoldPolicy instead
// of projecting it. Every other REDUCE/1 attribute (axes, keepDims/identity/
// count, scalars, operand shape/strides/order) passes through unconstrained
// for the vendor's own capability check (admission stack step 5) and build.
ProgramApiMapping reduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      ReduceMonoid monoid, ReduceFinalizeShape finalize);
// The same mapping for a vendor whose fold type differs from the storage
// type: `accumulator` is pinned to the region's accumulator attribute (a HALF
// or BFLOAT16 reduce folds in FLOAT32 natively, ReduceContract's aggregate()).
ProgramApiMapping reduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                      DataType accumulator, ReduceMonoid monoid, ReduceFinalizeShape finalize);

// The dense REDUCE/1 mapping a vendor single-primitive NORM reduction
// implements (ADR-0159 Section 5 G16): mirrors reduceRegionMapping's own
// shape exactly, but for a row whose per-element map is `premap` (ABS or
// SQUARE, never bare) instead of reduceRegionMapping's bare read -- the two
// builders can never both match the same row (`reduce_map` is pinned 0 here,
// 1 there). cuDNN's reduce_norm1 (SUM monoid, ABS premap, IDENTITY finalize)
// and reduce_norm2 (SUM monoid, SQUARE premap, SQRT finalize) are this
// builder's two intended callers; Accelerate's vDSP_svs/vDSP_sve are its
// cross-backend analogue. Every other attribute (axes, keepDims/identity/
// count, scalars, operand shape/strides/order) passes through unconstrained
// exactly as reduceRegionMapping's does.
ProgramApiMapping reducePreMapRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                            ReduceMonoid monoid, ReducePreMap premap, ReduceFinalizeShape finalize);
// The same mapping for a vendor whose fold type differs from the storage
// type (see reduceRegionMapping's own accumulator overload doc).
ProgramApiMapping reducePreMapRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                            DataType accumulator, ReduceMonoid monoid, ReducePreMap premap,
                                            ReduceFinalizeShape finalize);

// The dense REDUCE/1 mapping a vendor single-primitive INDEX reduction
// implements (ADR-0159 Section 5 G16): `monoid` is ARGMAX or ARGMIN --
// ReduceContract.h's own doc (indexPickIsFirstExtreme) states these are the
// only two index monoids "an emitted REDUCE's own first-extreme argmax/argmin
// primitive takes"; FIRST_MATCH/LAST_MATCH fold only through the expanded
// template and have no single-primitive form this builder states. The row's
// map is bare (`reduce_map` pinned 1, like reduceRegionMapping's value rows)
// and its finalize is IDENTITY (the position IS the accumulator -- native's
// own fold tracks it, ReduceContract.h's indexProgram doc: "the position is
// tracked by the generic fold ..., not by the finalize graph").
// `nan_policy` is unconditionally the first-NaN-exact text (ADR-0182): native's
// IndexMax / IndexMin pick the position of the FIRST NaN element and an all-NaN
// slice yields position 0 (ReduceMonoid's own doc comment), the SAME rule
// MAX/MIN state, never a per-vendor choice -- a vendor whose primitive skips a
// NaN, or lets a NaN win without proving it is the first (IEEE argmax), must
// not call this builder. `storage` is the compared VALUE's
// dtype; `indexType` (INT64 by default, matching argmax.cpp/argmin.cpp's own
// DECLARE_SHAPE_FN default) is the POSITION output's dtype, pinned to
// `output_storage_0` independently of `storage` -- the one structural
// difference from reduceRegionMapping, whose output always equals its input
// storage.
ProgramApiMapping indexReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           ReduceMonoid monoid, DataType indexType = DataType::INT64);
// The same mapping for a vendor whose compare type differs from the storage
// type (see reduceRegionMapping's own accumulator overload doc).
ProgramApiMapping indexReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                           DataType accumulator, ReduceMonoid monoid,
                                           DataType indexType = DataType::INT64);

// ── REDUCE/1 full-program projection (ADR-0159 central fold-merge region gap) ──
// A non-`simple` REDUCE/1 row (dispatchProgramMetadata's REDUCE case: more
// than one data stream, more than one pass, or a pass with non-empty extras)
// projects its WHOLE ReduceProgram, not just pass 0's triple: "stream_count"
// (ReduceContract::dataSrcs.size()), "pass_count" (ReduceProgram::passes.size()),
// "bias_correction" (the row's own scalars[0], variance/stdev's bias-correction
// flag), then for each pass i, "pass_<i>_monoid"/"pass_<i>_map"/
// "pass_<i>_finalize"/"pass_<i>_premap"/"pass_<i>_finalize_shape"/
// "pass_<i>_start"/"pass_<i>_map_materialized"/"pass_<i>_extra_count", then for
// each of that pass's extras e, "pass_<i>_extra_<e>_monoid"/
// "pass_<i>_extra_<e>_map"/"pass_<i>_extra_<e>_start" -- the same graphKey/ints
// form the single-pass "monoid"/"reduce_finalize" attributes above already use
// (RowDispatch.cpp's graphKey/ints/text/reals), just indexed per pass/extra the
// way the MATMUL case above indexes "right_address_<i>"/"parameter_address_<i>".
// A `simple` row (every row this pilot already projected before) never carries
// any of these: its attribute set is unchanged.
//
// decodeReduceProgramRegion reads them back generically off ANY resolved
// REDUCE/1 call, for a lane that needs the whole program rather than one
// builder's fixed shape: "pass_count"/"stream_count" through the throwing
// callInts (every builder below passes them through unconditionally), every
// "pass_<i>_..."/"pass_<i>_extra_<e>_..." name through the NON-throwing
// callAttribute (DelegationBackend.h) -- so a vendor primitive's own
// attributeReads() never has to name a per-call-varying count of literals,
// exactly the way LAYOUT/1's variadic operand lists need no fixed-arity
// attribute name either.
struct ReduceProgramExtraRegion {
  ReduceMonoid monoid = ReduceMonoid::SUM;
  std::string mapGraphKey;
  double start = 0.0;
};
struct ReduceProgramPassRegion {
  ReduceMonoid monoid = ReduceMonoid::SUM;
  std::string mapGraphKey;
  std::string finalizeGraphKey;
  ReducePreMap premap = ReducePreMap::NONE;
  ReduceFinalizeShape finalizeShape = ReduceFinalizeShape::OTHER;
  double start = 0.0;
  bool mapMaterialized = false;
  std::vector<ReduceProgramExtraRegion> extras;
};
struct ReduceProgramRegion {
  int streamCount = 1;
  bool biasCorrection = false;
  std::vector<ReduceProgramPassRegion> passes;
};
ReduceProgramRegion decodeReduceProgramRegion(const ResolvedProgramCall& call);

// The MOMENTS program (ReduceContract.h's ReduceMonoid::MOMENTS doc) reduce_variance
// / reduce_stdev / reduce_moments implement directly: one pass, monoid MOMENTS,
// exactly two extras (mean, M2, both reading the bare element) -- the 3-slot
// (n, mean, M2) FoldState a vendor moments/variance primitive (oneDNN Graph's
// reduction-with-variance, a BatchNorm-style mean/var primitive) computes in one
// pass. `standardDeviation` selects which of momentsFinalize's two finalize
// graphs (ReduceContract.h, public) the row's own pass_0_finalize must equal --
// never a ReduceFinalizeShape enum, since momentsFinalize's select-chain is
// OTHER under reduceFinalizeShapeOf either way (the one structural fact that
// tells variance/stdev apart is the finalize MATH, not its shape).
// `biasCorrected` pins "bias_correction" the same way `monoid` pins reduce_sum
// apart from reduce_mean elsewhere. Every other attribute (axes, keepDims/
// identity/count, operand shape/strides/order) passes through unconstrained,
// same as reduceRegionMapping. The row states the accumulator native folds
// MOMENTS in (momentsFoldAccumulator, ReduceContract.h: DOUBLE whatever the
// storage), which is what a vendor primitive that folds in f64 computes.
ProgramApiMapping momentsReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                             bool standardDeviation, bool biasCorrected);
// The same mapping for a vendor whose fold type differs from native's
// (momentsFoldAccumulator, DOUBLE: ReduceContract.h's doc on
// ReduceMonoid::MOMENTS, "all f64 regardless of the input type"): the row
// states the vendor's real accumulator, so a call whose native accumulator
// differs is declined by name ("API mapping does not cover the region's
// compute/storage types"), never claimed to fold in f64.
ProgramApiMapping momentsReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                             DataType accumulator, bool standardDeviation, bool biasCorrected);

// reduce_logsumexp's two-pass program (ReduceContract.cpp's logSumExpProgram):
// pass 0 is a bare MAX (the row-max shift, identity -inf), pass 1 is a SUM
// whose map/finalize apply the shift-exp-log-unshift math (ReduceMonoid::
// ONLINE_SOFTMAX's doc: the same shift this monoid generalizes). Identified
// structurally by "pass_count" == 2 and the two passes' own monoids alone
// (MAX then SUM, each with zero extras) -- the ONE two-pass MAX-then-SUM
// REDUCE/1 program today -- never by pass 1's own map/finalize graph key: that
// graph's exp/log equations are built from KernelSpecBuiltinRegistration.h's
// expEquation/logEquation, declared "Internal to the builtin catalog
// translation units ... not part of the public KernelSpec surface" (that
// header's own doc comment), so this builder does not, and must not,
// reconstruct them. A vendor whose single primitive proves it implements
// reduce_logsumexp's exact two-pass math registers through this builder;
// pass_1_map/pass_1_finalize stay pass-through, unconstrained, for a vendor
// that wants to read them anyway.
ProgramApiMapping logSumExpReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage);
// The same mapping for a vendor whose fold type differs from the storage type
// (see reduceRegionMapping's own accumulator overload doc).
ProgramApiMapping logSumExpReduceRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                               DataType accumulator);

// Forward-declared rather than pulled in via EpilogueDescriptor.h /
// EpilogueContracts.h (which already include THIS header): ELEMENTWISE/1's
// region is keyed on the same central activation classifier the fused-epilogue
// consumers use (EpilogueContracts.h's classifyActivationDispatch), never on
// op names or a rebuilt ExprGraph, so a single enum value is all this header
// needs in scope.
enum class EpilogueActivation : uint8_t;

// The dense ELEMENTWISE/1 mapping a vendor single-primitive per-element
// transform implements (ADR-0155 Section 9 step 3, corrected to key on the
// central activation classifier rather than graph text): the MAP row's body,
// at one of `storage`'s compute/storage dtypes, classifies via
// EpilogueContracts.h's classifyActivationDispatch to exactly `activation`
// with an empty rejection. This is the SAME projection every activation-
// delegating vendor (cuDNN activations, MIOpen, MPS, ACL) reuses: only the
// (storage, activation) pair varies per entry. Every classifier-derived
// attribute (activation_parameters, clamp_nan, activation_numerics) and every
// operand shape/stride/order attribute passes through unconstrained for the
// vendor's own capability check (admission stack step 5) and build -- a
// vendor primitive proven exact on the domain its capability() admits for one
// activation at one storage type needs only one entry. `approximateTranscendental` declares
// (ProgramApiMapping::approximateTranscendental, NumericsPermission.h) that
// `entry` evaluates the activation's transcendental a few ulp from native's
// libm rather than bit-exactly, so the mapping resolves only under the
// approximate-transcendental permission; default false keeps every existing
// caller's bit-exact contract unchanged. Also pins `elementwise_body` to
// ACTIVATION (below): every entry this builder makes is, by construction,
// the activation shape, so it can never match a region the plain unary-math
// shape (unaryElementwiseMapping) produced, and vice versa.
ProgramApiMapping elementwiseRegionMapping(const char* api, const char* entry, int revision, DataType storage,
                                            EpilogueActivation activation, bool approximateTranscendental = false);

// ELEMENTWISE/1's body shape (ADR-0155 Section 1): ACTIVATION is the existing
// shape above (classifyActivationDispatch recognises the one-stream body as
// exactly one activation). UNARY_MATH is a bare unary math primitive with no
// activation semantics at all -- classifyUnaryMathDispatch / below. The
// dispatchProgramMetadata MAP case always projects exactly one of the two as
// the region's `elementwise_body` attribute, so a vendor entry built from one
// builder can never match a region the other builder's shape produced.
enum class ElementwiseMapBody : uint8_t { ACTIVATION = 0, UNARY_MATH = 1 };

// Classifies a RowProgramKind::MAP dispatch's one-tensor-stream body as a
// bare unary math primitive -- structural/ExprOp-only (ADR-0141: a lane or
// classifier never branches on an op name), reusing KernelExpr.h's ExprOp
// directly rather than a parallel enum. Recognises, over the one stream
// input's own leaf node:
//   - a direct unary ExprOp (NEG, ABS, SQRT, ROUND, RINT, EXP, LOG, EXPM1,
//     LOG1P, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, ASINH, ACOSH,
//     ATANH, ERF, ERFC, NOT) applied directly to the input, with no STORAGE_ROUND
//     or other wrapper between them -- ERF (ADR-0159 Section 5 item G3) and
//     NOT (Section 5 G18, logical_not -- distinct from the integral-only
//     BIT_NOT) are each a bare unary ExprOp (the "erf" / "logical_not" row's
//     own body), never an EpilogueActivation member: neither has any
//     activation/squash semantics,
//     exactly like every other transcendental in this list;
//   - a constant-exponent power idiom, always reported as ExprOp::POW with
//     `exponent` set (unified so a vendor row never
//     discriminates these by which raw ExprOp the native body happened to
//     use -- `unary_op` alone used to be DIV for reciprocal and MUL for
//     square, which collided once rsqrt/cube needed the same two raw ops for
//     a DIFFERENT idiom; every constant-exponent idiom now carries its own
//     `exponent` and is never confused with another by `unary_op` alone):
//       * square:    MUL(x, x) over the SAME input leaf twice, or a bare
//                     POW(x, CONST_F(2.0)) body -- exponent = 2.0.
//       * cube:      STORAGE_ROUND(MUL(STORAGE_ROUND(MUL(x, x)), x)) --
//                     KernelSpecOpTable.cpp's cubeEquation, operand order
//                     either way -- or a bare POW(x, CONST_F(3.0)) body --
//                     exponent = 3.0.
//       * reciprocal: DIV(CONST_F(1.0), x) (native's single division, never
//                     a reciprocal-estimate/Newton-Raphson refinement), or a
//                     bare POW(x, CONST_F(-1.0)) body -- exponent = -1.0.
//       * rsqrt:      DIV(CONST_F(1.0), STORAGE_ROUND(SQRT(x))) --
//                     KernelSpecFusedMembers.cpp's RSqrt body -- or a bare
//                     POW(x, CONST_F(-0.5)) body -- exponent = -0.5.
// `op` receives the governing ExprOp (POW for every constant-exponent idiom
// above -- see `exponent` -- the direct unary op otherwise) on success.
// `exponent` is set for every idiom above and otherwise left unmodified by a
// successful match (callers must not read it unless `op == ExprOp::POW`).
// False on a composed body, a body wrapped in anything else, or any op
// outside the list/idioms above -- including every binary/ternary op
// classifyBinaryElementwiseBody (ElementwiseBinaryRegion.h) or
// classifyActivationDispatch already claims, so the two classifiers never
// both recognise the same body.
bool classifyUnaryMathDispatch(const RowDispatch& dispatch, ExprOp& op, double& exponent);

// The shared repeated-multiplication decomposition for a `classifyUnaryMathDispatch`-reported
// `ExprOp::POW` idiom with a small positive integer `exponent` (2 or 3: square, cube).
// Returns the number of IEEE-754 correctly-rounded multiplies that reproduce the exponent exactly
// -- 1 for square (x*x), 2 for cube ((x*x)*x) -- or 0 for any other exponent (reciprocal's -1.0,
// rsqrt's -0.5, or anything this decomposition does not cover), in which case the caller keeps
// treating the call as a vendor-specific POW algorithm instead.
//
// This exists because a general power ALGORITHM (dnnl's eltwise_pow, or any vendor's equivalent)
// is not necessarily what native computes for an integer exponent: native's simdOps::Square/Cube
// are repeated multiplication (d1*d1, d1*d1*d1), not exp(n*log|x|). A vendor whose power primitive
// evaluates the general real-power form (measured for oneDNN's eltwise_pow at beta=3: 36/256
// 1-ulp diffs against native in KernelSpecLaneRowParityTest, ONEDNN_GRAPH/cube/FLOAT/EMIT) must
// NOT bind an integer-exponent POW row to that primitive. This function is the one shared place
// that fact lives, so every delegation backend with a binary multiply primitive (oneDNN's
// `binary_mul`, or any other vendor's elementwise multiply) can implement square/cube bit-exactly
// via `integerPowMultiplySteps(exponent)` chained multiplies instead of rediscovering the same
// ulp evidence per backend, or worse, assuming its own pow primitive is exact without measuring.
int integerPowMultiplySteps(double exponent);

// The dense ELEMENTWISE/1 mapping a vendor single-primitive unary math
// primitive implements (ADR-0155 Section 1), mirroring elementwiseRegionMapping's
// own shape but for UNARY_MATH instead of ACTIVATION: `op` is the ONE pattern
// match (classifyUnaryMathDispatch already proved the one-stream body IS
// exactly `op`, and for a constant-exponent idiom, exactly `exponent` too),
// so a vendor entry only pins which op (plus, for POW, which exponent) and
// which storage/compute type its own primitive implements. `exponent` is
// ignored (and should be left at its default 0.0) for every `op` other than
// `ExprOp::POW`; passing it for a non-POW op is a defect, not a no-op, since
// the constraint it adds would then require an attribute the classifier
// never sets for that op. `compute` need not equal
// `storage`: native widens a HALF/BFLOAT16 element to FLOAT32 for several of
// these primitives exactly as it does for an activation
// (DataTypeUtils/ReduceContract's own aggregate() widening policy) -- a
// vendor registering a HALF/BFLOAT16 storage entry states its real compute
// type here instead of a silent FLOAT32 literal.
// `approximateTranscendental` follows the SAME correctly-rounded policy
// elementwiseRegionMapping's activations do: NEG/ABS/SQRT/ROUND/RINT and the
// square/cube/reciprocal/rsqrt idioms (a single multiply/divide/power
// sequence) are correctly rounded in IEEE and must NEVER pass true; every
// transcendental (EXP, LOG, EXPM1,
// LOG1P, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, ASINH, ACOSH, ATANH,
// ERF) passes true unless the vendor has proved bit-exactness against native
// libm for that op at that storage type.
ProgramApiMapping unaryElementwiseMapping(const char* api, const char* entry, int revision, ExprOp op,
                                          DataType storage, DataType compute, bool approximateTranscendental,
                                          double exponent = 0.0);

// Decodes a resolved ELEMENTWISE/1 unary call's "unary_op" attribute (set by
// unaryElementwiseMapping above) and reports whether it names the
// complementary-error-function branch. A vendor lane that needs to pick
// between two library entry points for the same admitted region (e.g. a
// combined erf/erfc primitive choosing dnnl::algorithm::eltwise_erf vs. the
// complementary form, or libm erf vs erfc) reads the answer through here
// instead of restating the ExprOp::ERFC comparison itself.
bool resolvedUnaryMathOpIsErfc(const ResolvedProgramCall& call);

// A resolved POOL/1 / CONVOLUTION/1 call's attributes, decoded once for every
// translating lane: the region's geometry, layout, operand roles and pooling
// literals, each validated against the spatial rank. `reason` is non-empty
// when the call is not a complete region (the lane throws it as a defect:
// resolution already matched the mapping).
struct WindowRegion {
  std::string reason;
  // The row's own central composition (KernelSpec's convolutionExpansion /
  // ConvolutionContract::expansion), decoded from the resolved call's
  // "expansion" attribute -- dispatchProgramMetadata's window/convolution
  // branch always projects it, and windowRegionMapping now carries it through
  // as a pass-through attribute (it was already a hard constraint there, the
  // same way `unit_dilation` is both) so a vendor's run()/capability() can
  // read `region.expansion` directly instead of re-deriving an op-kind tag by
  // parsing the registered entry-name string (e.g. onednnConvolution.cpp's
  // kindOfEntry(call.entry), which only ever worked because this file names
  // every entry it registers with a "Depthwise"/"Deconv" prefix -- fragile
  // and not available to a caller that never sees the entry string at all).
  ConvolutionExpansion expansion = ConvolutionExpansion::NONE;
  int spatial = 0;
  std::vector<LongType> kernel, strides, dilations, padsBegin, padsEnd, spatialInput, spatialOutput;
  bool channelsFirst = true;  // data_layout NCX (true) or NXC
  // data, weights, bias, history, length, historyOutput
  std::vector<LongType> roles;
  // pointwise, gradient, dataGradient, weightGradient, pointwiseGradient, biasGradient
  std::vector<LongType> extended;
  LongType depthMultiplier = 0;
  bool hasBias = false;
  int weightLayout = 0;
  bool hasMaxSeed = false;
  double maxSeed = 0.0;
  int excludePad = -1;  // -1: the mapping carries no exclude_pad literal
  // The matched max_policy constraint (empty for a convolution region): the max rule the translator realizes.
  std::string maxPolicy;
  bool ok() const { return reason.empty(); }
  bool forwardOnly() const {
    for (LongType role : extended)
      if (role >= 0) return false;
    return true;
  }
  // The ONE symmetric pad value a vendor whose descriptor accepts only one pad per spatial axis
  // should pass for `axis`, and the zero-fill extension the DATA operand (and, for a backward
  // row, the data-GRADIENT OUTPUT) needs baked onto its front/trailing edge so that running the
  // vendor with that symmetric pad over the (possibly enlarged) operand reproduces this region's
  // true, possibly-asymmetric padsBegin[axis]/padsEnd[axis] intent exactly.
  //
  // base = min(padsBegin, padsEnd) is the only choice that keeps BOTH extras below non-negative
  // for every shape this region decodes:
  //   - the common asymmetric-SAME trailing remainder (padsBegin <= padsEnd, e.g. an odd total
  //     pad placed on the trailing side by this codebase's pad resolution): base = padsBegin,
  //     frontExtra = 0, trailingExtra = padsEnd - padsBegin. Matches the pre-existing
  //     WindowPadAdapter / miopenConvTrailingInputPadding behavior exactly (that code already
  //     anchors on padsBegin because padsBegin is always the min in this shape).
  //   - CAUSAL (padsBegin > padsEnd, typically padsEnd == 0: the entire kernel-minus-one extent
  //     pads the front, none after): base = padsEnd, frontExtra = padsBegin - padsEnd,
  //     trailingExtra = 0. Matches checkConv2dCUDNNPadCausal / miopenCausalPrePad's own
  //     pad-at-offset-pH-with-vendor-pad-0 behavior exactly (those hand files assume padsEnd==0;
  //     this generalizes to any padsEnd <= padsBegin).
  //
  // Centralizes the formula duplicated across mps_conv.mm, miopenUtils.h
  // (miopenConvTrailingInputPadding / miopenCausalPrePad), cudnnUtils.cu
  // (checkConv2dCUDNNPadAsymmetric / checkConv2dCUDNNPadCausal) and
  // OneDnnGraphKernelExprLane.cpp (ADR-0159).
  LongType windowPadBase(int axis) const {
    const LongType begin = padsBegin.at(static_cast<size_t>(axis));
    const LongType end = padsEnd.at(static_cast<size_t>(axis));
    return begin < end ? begin : end;
  }
  LongType windowPadFrontExtra(int axis) const {
    return padsBegin.at(static_cast<size_t>(axis)) - windowPadBase(axis);
  }
  LongType windowPadTrailingExtra(int axis) const {
    return padsEnd.at(static_cast<size_t>(axis)) - windowPadBase(axis);
  }
};
WindowRegion decodeWindowRegion(const ResolvedProgramCall& call);

// The weights permutation into the [leading channel slot, trailing channel
// slot, kernel...] order (convolutionWeightsToFormat1) an API reads as
// OIX / IOX, with a grouped row's [mC, iC] slots swapped so the group (iC)
// leads; empty when the permutation is the identity. `groups` is the
// weights' own iC extent for a grouped row, 1 otherwise.
struct WindowWeights {
  std::string reason;
  std::vector<int64_t> permutation;
  LongType groups = 1;
};
WindowWeights windowWeights(const WindowRegion& region, const std::vector<LongType>& weightShape, bool grouped);

// The one max-pooling seed composition (kWindowMaxPolicy): native's running
// window maximum starts at `seed` and takes a tap only when it is strictly
// greater, so a NaN tap never wins and a window that reaches no in-range tap
// yields the seed. A vendor maximum states it exactly as
//   pooled = seed_pick( vendorMax( seed_pick(tap) ) )
// where seed_pick(x) = sd_max(x, seed) under `pick` (exprOpOrderedPick(MAX):
// the seed wins a NaN or a tie). Both applications are required: the inner
// one removes NaN before a vendor max that would propagate it, the outer one
// is the all-padding window's value.
struct WindowMaxSeed {
  double seed = 0.0;
  OrderedPick pick;
};
WindowMaxSeed windowMaxSeed(const WindowRegion& region);

// The tap geometry of a window region along one spatial axis, in native's tap order (the pooling helpers' taps
// ascend along every axis, the last axis fastest). Tap t of output o reads input index
// o * stride - padBegin + t * dilation along the axis: source[o] is that index clamped into the input, and valid[o]
// says whether it was in range (a clamped read is padding, never a tap). Nothing is padded: a lane reads each tap
// plane at `source` and masks it with `valid`. hasTap[o]: output o has at least one in-range tap along this axis.
struct WindowAxisTap {
  std::vector<LongType> source;
  std::vector<uint8_t> valid;
  bool allValid = true;
};
struct WindowAxisTaps {
  std::vector<WindowAxisTap> taps;
  std::vector<uint8_t> hasTap;
  bool everyOutputHasTap = true;
};
// The separable form of native's window max fold (kWindowMaxNanFirstPolicy). An output's in-range taps are the
// product of its per-axis in-range taps, and native's tap order is row-major over that product, so folding the last
// axis first and each earlier axis over those partials is native's fold exactly: the ordered combine
// sd_nanFirstMaxCombine (templatemath.h) is associative, and an axis with no in-range tap leaves the window empty
// (+0). Geometry only: a lane realizes the fold with its own slice / compare / select primitives.
struct WindowTapPlan {
  std::string reason;
  std::vector<WindowAxisTaps> axes;
  bool ok() const { return reason.empty(); }
};
WindowTapPlan windowTapPlan(const WindowRegion& region);
// First matching declarative mapping in registration order; no emission or
// callback probing. False supplies a precise rejection and leaves call empty.
bool resolveProgramMapping(const RowDispatch& dispatch, const std::vector<ProgramApiMapping>& mappings,
                           ResolvedProgramCall& call, std::string& rejection);
// Stages for a complete mapped region: one call, no primitive-only family gate.
KernelStages mappedProgramStages(const RowDispatch& dispatch);

// ADR-0167 per-op routing policy, Level 3 ("in-lane"). The
// nd4j.dsp.opLaneRoute rule (if any) matching `dispatch`'s row at `laneName`,
// resolved identically by both runtime admission/emission (admitSlot<Lane>,
// RowDispatchTemplates.h) and the KernelLaneCoverage census -- the same
// single-decision-point contract resolveProgramMapping already gives the
// mapped-vs-own-tokens choice. `hasRule == false` means "no rule: today's
// mapped-then-own-tokens precedence, unchanged".
struct InLaneRouteDecision {
  bool hasRule = false;
  // Choices in listed order, restricted to "mapped"/"translated" with any
  // lane qualifier already stripped (a choice qualified for a DIFFERENT lane
  // than `laneName` is never included here -- it simply never applies).
  std::vector<std::string> choices;
  std::string ruleText;  // the matched rule, for fail-closed messages; empty when !hasRule
};
InLaneRouteDecision resolveInLaneRouteDecision(const RowDispatch& dispatch, const std::string& laneName);

// Census-facing form: the matched nd4j.dsp.opLaneRoute rule text for
// (`rowName`, `dtypeToken`, `laneName`), or "DEFAULT" when none matched --
// exported next to KernelLaneCoverage.cpp's existing `route` field as
// `routePolicy` (ADR-0167 observability). `dtypeToken` is the same short
// coverage code (e.g. "F32") the census already uses
// (nativeCoverageDtypes()/kernelDTypeBitNames()), not a DataType value, so
// this does not need a RowDispatch to call.
std::string describeInLaneRoutePolicy(const std::string& rowName, const std::string& dtypeToken,
                                       const std::string& laneName);

// Shared position programs are generated from the existing family coordinate
// templates, once centrally. They contain only ExprGraphs, bounded TAKE reads
// and storage-preserving SELECTs, never a backend callback or an op identity.
struct PositionRead {
  int input = -1;
  int address = -1;  // output of indices
  int owns = -1;     // boolean output of indices, -1 means unconditional
};
struct PositionBodyControl {
  int input = -1;          // dispatch input
  LongType element = 0;    // fixed element read
  DataType readAs = DataType::UNKNOWN;
};
// The kernel status record (execution/KernelStatusRecord.h) of a position program whose contract guards a control
// (LayoutRuntimeGuard::statusCode: matrix_band_part's tensor bounds), built only for a dispatch that claims the record
// (RowDispatch::kernelStatusCode: a lane binding device memory, where the host could not check a device-resident
// value). One per guard, in the contract's check order; refuse / position / limit are outputs of `indices`: whether
// the guard refuses this call's control (a value above its largest admitted one, or a UINT64 above the signed range,
// which the index type reads as negative), the value (such a UINT64 saturated to INT64_MAX, as integerScalarAsLong
// reads it) and the largest admitted value. The emitter claims the record with each in order, so a refused first
// guard names the call, as the native check order does.
struct PositionRefusal {
  int32_t code = 0;
  int refuse = -1;    // boolean output of indices
  int position = -1;  // output of indices
  int limit = -1;     // output of indices
};
struct PositionProgram {
  std::string reason;
  std::vector<LongType> shape;
  ExprGraph indices;  // INPUT 0 = C-logical output position; others = controls
  std::vector<std::pair<int, LongType>> controls;  // input and fixed element
  // Per control: the exclusive limit of the non-negative values its contract's
  // runtime guard admits (LayoutRuntimeGuard: "negative, or below limit"), or
  // -1 when no guard covers the control. A guarded control's value is
  // negative (a whole side kept) or in [0, limit), which a lane declaring
  // LaneTableTraits::guardNormalizedInt32Controls receives as INT32.
  std::vector<LongType> controlGuardLimits;
  // The guarded controls' kernel status record claims (PositionRefusal); empty unless the dispatch claims the record.
  std::vector<PositionRefusal> refusals;
  std::vector<PositionRead> reads;
  LayoutFill fill;
  int fillValue = -1;  // exact integer literal output of indices
  bool movement = false;
  // Creation: indices output 0 converted to compute, then body, then one
  // output-storage conversion. An empty body keeps the integral index result.
  ExprGraph body;
  // Values the body reads, live, on every execution (lin_space's start/stop,
  // range's start/delta): each is TAKEn at its fixed element in the operand's
  // own storage, NARROWed to `readAs` -- the type the native op reads it as
  // (lin_space: e<double>, range: e<T> of its output type T) -- WIDENed from
  // there into `compute`, and handed to the body as INPUT 1 + k. Unlike
  // `controls`, never an index.
  std::vector<PositionBodyControl> bodyControls;
  DataType compute = DataType::INT64;
  bool supported() const { return reason.empty(); }
};
bool hasPositionProgram(RowProgramKind kind);
PositionProgram positionProgramOf(const RowDispatch& dispatch, size_t output);
ConvolutionColumnProgram dispatchColumnProgram(const RowDispatch& dispatch);
// im2col / col2im: the column program above. Every other CONVOLUTION row is
// served by dispatchConvolutionSchedule (or declines with its typed reason).
bool isColumnConvolution(const RowDispatch& dispatch);
// The forward-convolution schedule from the slot's bound data / weights /
// bias operands (d.convolution.bindings) and output 0.
ConvolutionSchedule dispatchConvolutionSchedule(const RowDispatch& dispatch);
// A MAC-loop-only convolution row -- a gradient (CONV/DEPTHWISE_IM2COL_GEMM_BP,
// convolutionGradientScheduleOf) or a transposed convolution and its gradient
// (DECONV_GEMM_COL2IM[_BP], deconvolutionScheduleOf): one schedule per written
// output, each its own stage whose part is the output it writes.
bool isMacOnlyConvolution(const RowDispatch& dispatch);
// The outputs a CONVOLUTION row's schedules write: {0} for a forward or
// transposed row, the bound data / weight / bias gradient outputs for a
// gradient row.
std::vector<int> dispatchConvolutionOutputs(const RowDispatch& dispatch);
// The schedule writing slot output `output` (dispatchConvolutionOutputs).
ConvolutionSchedule dispatchConvolutionSchedule(const RowDispatch& dispatch, int output);

// A separable convolution (sconv2d SEPARABLE_IM2COL_GEMM, sconv2d_bp
// SEPARABLE_IM2COL_GEMM_BP) whose bindings wire a pointwise weights operand
// (ConvolutionBindings::pointwise >= 0): the one case dispatchConvolutionSchedule
// above cannot serve as a single MAC-loop schedule, because its own depthwise
// stage's result (sconv2d's z_dw) feeds a second, independent 1x1 pointwise
// MAC loop rather than this row's own output -- dispatchSeparableConvolutionParts
// below schedules it instead. False for every other row, including a
// depthwise-only separable row (bindings.pointwise < 0), which
// dispatchConvolutionSchedule/dispatchConvolutionOutputs already serve directly
// as depthwise_conv2d(_bp)'s own schedule.
bool isSeparableConvolutionWithPointwise(const RowDispatch& dispatch);

// The ordered parts a pointwise-wired separable convolution's forward or
// gradient row runs, each its own plain (never separable) CONVOLUTION-kind
// RowDispatch -- a depthwise or pointwise forward schedule
// (dispatchConvolutionSchedule) or gradient view (dispatchConvolutionSchedule
// (dispatch, output) through isMacOnlyConvolution) dispatchStages/admitStage/
// emitMemberStage already admit and emit unchanged -- plus the plan scratch
// they pass intermediates through. Reuses the SAME kind-agnostic staged-part
// machinery a composed MATMUL row's own matmulParts already does (ADR-0156
// 4a): a part's own extended operand index (RowDispatch::partInputRoles,
// matmulOperandIsScratch's encoding, realCount = `dispatch.slot.inputs.size()`)
// names a scratch ordinal instead of a real input; a part that fills scratch
// instead of a real output sets RowDispatch::partOutputScratch; a part whose
// own output does not land at its sequence index sets
// RowDispatch::matmulAddressing.outputIndex (that field's own documented,
// kind-agnostic purpose -- never read as "this part is a GEMM" here). Rebuilt
// fresh on every call, as cheap bookkeeping as every other
// dispatchConvolutionSchedule call already is; never cached, so no part is
// ever read after the statement that asked for it returns.
struct SeparableConvolutionParts {
  std::string rejection;
  std::vector<RowDispatch> parts;
  // One KernelScratch-shaped entry per scratch ordinal `parts` names: never
  // the uniform compute type a composed MATMUL row's own scratch always is
  // (RowDispatch.h's matmulScratchOperand WIDENs HALF/BFLOAT16 to FLOAT32) --
  // a separable row's own intermediate stays in its own float storage type,
  // matching native ConvolutionUtils::matmulOutputType(x, wD)'s same-dtype
  // result and the type native holds it in (convolutions_sconv2d.cpp).
  std::vector<LongType> scratchElements;
  std::vector<DataType> scratchTypes;
  bool ok() const { return rejection.empty(); }
};
SeparableConvolutionParts dispatchSeparableConvolutionParts(const RowDispatch& dispatch);

struct DispatchScanGeometry {
  std::vector<int> axes;
  LongType count = 1;
  LongType rows = 1;
  DataType accumulator = DataType::UNKNOWN;
};
DispatchScanGeometry dispatchScanGeometry(const RowDispatch& dispatch);

// Whole-tensor presentation from the SAME component/digit addressing used by
// streamed contraction. A direct reshape needs no index arithmetic. Otherwise
// index maps a canonical flat position to the operand's C-logical flat index.
enum class StaticViewKind : uint8_t { RESHAPE, PERMUTE, SLICE, BROADCAST };
struct StaticViewStep {
  StaticViewKind kind = StaticViewKind::RESHAPE;
  std::vector<LongType> inputShape, outputShape;
  std::vector<int> axes;
  std::vector<LongType> starts, strides;
};
struct StaticTensorPresentation {
  std::vector<StaticViewStep> steps;
  std::string reason;
  bool supported() const { return reason.empty(); }
};
StaticTensorPresentation inverseStaticPresentation(const StaticTensorPresentation& view);
bool resolveStaticPresentation(const StaticTensorPresentation& view, DataType storage, QuantFormat quant,
    const DeviceProfile& device, const std::vector<ProgramApiMapping>& mappings,
    std::vector<ResolvedProgramCall>& calls, std::string& rejection);
struct MatmulWholePresentation {
  std::vector<LongType> shape;
  ExprGraph index;
  bool direct = false;
  StaticTensorPresentation presentation;
};
MatmulWholePresentation matmulWholePresentation(const std::vector<MatmulDim>& dims,
    const std::vector<LongType>& shape, const std::vector<MatmulDim::Component>& components);

// The whole-tensor canonical form of a contraction: rank 3 ({batch,m,k},
// {batch,k,n}, {batch,m,n}), or rank 2 when no operand or output carries a
// BATCH digit (a plain matrix product), so a whole-space lane's RESHAPE onto
// it is the identity every tokenReshape elides instead of three unit-batch
// reshapes around the contraction. One answer for the whole-space emission,
// its admission and the CONTRACT region a delegating lane resolves, so the
// operands a mapped call receives always match the shapes it was resolved for.
struct MatmulCanonical {
  std::vector<LongType> left, right, output;
  std::vector<MatmulDim::Component> leftComponents, rightComponents, outputComponents;
  int kAxis = 2;  // the left operand's K axis within `left`
};
MatmulCanonical matmulCanonical(const MatmulAddressing& a);

// The process-lifetime copy of a row the dispatcher composed, keyed by
// `key` (the composition's inputs, spelled out): the same key always
// answers the same pointer, so program caches keyed on it stay stable.
const KernelSpec* internProgramSpec(const std::string& key, const KernelSpec& spec);

// THE only place a row's category / expansion fields are read to pick its
// program. Every backend's `row->category ==` switch is replaced by this.
RowDispatch dispatchSlot(const SlotDescriptor& slot);
// The shared slot signature form, dispatchSlot(describeSlot(...)), is in
// RowDispatchSlot.h.

// ---------------------------------------------------------------------------
// 2b. Runtime state (ADR-0126): the ONE definition of a RUNTIME_STATE
//     operand's contents and of the advance a dispatched draw implies. No
//     plan or lane computes RNG words on its own.
// ---------------------------------------------------------------------------
//
// A RUNTIME_STATE operand holds what its RuntimeStateContent names: a
// GENERATOR operand is the four UINT32 words of the draw's generator: root
// lo, root hi, node lo, node hi (the RandomGenerator layout little-endian, so
// a device-resident generator copy IS the operand); a STEP_SEED operand is
// the seed's two little-endian UINT32 words, lo then hi (its little-endian
// INT64 bytes), and a GENERATED_OFFSET operand one little-endian
// INT32, each copied from its centrally declared live IArg
// (runtimeStateIArgOrdinal). A plan refreshes scalar operands when
// updateRuntimeIArgs changed their IArgs (the segment's runtime-value
// generation), never through pointer/argument-table generations. A
// SHAPE_TABLE operand (ADR-0194) is the dispatch's runtime shape table
// (RuntimeShapeTable.h) serialized from its described operands at the width
// its element type names; it reads no IArg and no generator.
//
// The draw's generator, derived from the plan-bound `generator`:
//   * a row with a seed argument (describeRandomSeedArgument) draws from
//     `generator` reset by applyRandomSeedArgument(seed IArg) -- native's
//     per-execution reset, which persists;
//   * a LOCAL_ROOT_SEED row (describeRandomStreamSource) draws from
//     RandomGenerator(rootSeed, seed != 0 ? seed : generator.nodeState()),
//     never from `generator` itself;
//   * every other drawing row draws from `generator` unchanged.
graph::RandomGenerator runtimeStateGenerator(const RowDispatch& dispatch, size_t stateIndex,
                                             const graph::RandomGenerator& generator);

// The bytes of dispatch.runtimeState[stateIndex] for one execution, drawn
// from `generator` as above. Plans stage them before each execution or
// replay that reads the operand by value (CPU, Vulkan command-buffer input
// staging). A lane whose operand is the device-resident generator copy
// (CUDA: RandomStateLease) refreshes that copy with runtimeStateGenerator's
// value when it differs from the live generator (seed-argument and
// LOCAL_ROOT_SEED rows) instead of staging bytes.
// STEP_SEED carries its declared seed IArg as two little-endian UINT32 words
// (lo, hi: the seed's little-endian INT64 bytes);
// GENERATED_OFFSET carries its declared offset IArg as little-endian INT32.
// These are ordinary runtime values, not generator state. The four-argument
// overload reads the execution's live IArgs; the three-argument overload
// reads the snapshot used to describe the dispatch. Replay passes live IArgs
// for scalar operands independently of pointer/argument-table generations.
std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                       const graph::RandomGenerator& generator);
std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                       const graph::RandomGenerator& generator, const std::vector<LongType>& iArgs);

// Content/index-aware live binding API. Scalar-only calls pass nullptr: no
// dummy generator is constructed or dereferenced. A GENERATOR operand requires
// its actual generator. The reference overloads above preserve their ABI.
std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator* generator, const std::vector<LongType>& liveIArgs);
// The same, with the execution's live tArgs: the only overload that stages a
// BOUND_WORDS operand (the others throw for one, by name). Its words come from
// the LIVE tArgs (the current plan slot's, SlotArgs::runtimeTArgs), never the
// described slot's: an artifact shared by two plans that differ only in their
// bounds (the bounds never enter its identity, compilationTArgs) binds each
// plan's own, as STEP_SEED binds each call's live seed IArg.
std::vector<uint8_t> runtimeStateBytes(const RowDispatch& dispatch, size_t stateIndex,
                                      const graph::RandomGenerator* generator, const std::vector<LongType>& liveIArgs,
                                      const std::vector<double>& liveTArgs);
// The state index of the dispatch's BOUND_WORDS operand holding word `word`
// (its ordinal among the dispatch's BOUND_WORDS operands); throws when absent.
int runtimeBoundWordState(const RowDispatch& dispatch, int word);
RuntimeStateContent runtimeStateContent(const RowDispatch& dispatch, size_t stateIndex);
// Whether the dispatch draws or decodes per-call state: a GENERATOR,
// STEP_SEED or GENERATED_OFFSET operand. A SHAPE_TABLE operand is not a draw:
// its value is a function of the plan's own shapes, so it neither orders the
// dispatch against other draws nor stops a range from fusing it. The one
// predicate every "a stateful draw needs its own ordered dispatch" rule reads.
bool dispatchDrawsRuntimeState(const RowDispatch& dispatch);
// Appends the dispatch's SHAPE_TABLE operand (ADR-0194): INT32 or INT64
// [layout words] by the index-width class its described operands need, with
// the next reserved runtime-operand id. A family whose program reads its
// extents from the table calls this when it describes the dispatch, with every
// count its program forms from them (a stage row product: section 4's derived
// counts) in `derivedCounts`.
void appendRuntimeShapeTable(RowDispatch& dispatch, const std::vector<LongType>& derivedCounts = {});
// The SHAPE_TABLE's argument words (ADR-0194): the shapeTableIArgs sizes, then one word per SCALAR_INTEGRAL source
// (RowDispatch::integralScalarSources). Every layout of the dispatch's table is RuntimeShapeTableLayout::of(slot, this).
size_t shapeTableArgumentCount(const RowDispatch& dispatch);
// The value of one SCALAR_INTEGRAL source for an execution of `slot` whose live iArgs are `iArgs`: an input's
// extent, element count or rank, an iArg (its declared default when the call omits it) or a bArg (0 or 1). Empty on
// success, else why the call cannot supply it. The one function the description (describeMap) and every table
// refresh read.
std::string integralScalarSourceValue(const RowDispatch::IntegralScalarSource& source, const SlotDescriptor& slot,
                                      const std::vector<LongType>& iArgs, LongType& value);
// Every source's value for that execution, in ordinal order; throws when the execution cannot supply one.
std::vector<LongType> integralScalarValues(const RowDispatch& dispatch, const std::vector<LongType>& iArgs);
// The window a slice-gradient row (KernelSpec::sliceWindowScatter) places its data input (dL/dz, input 1) into,
// over x (input 0), resolved by the native op's own resolution (ops::sliceWindow, ops::resolveStridedSliceBpWindow).
// Per x axis: the first index, the signed step and the element count. Per dL/dz axis: the x axis it walks, or -1 for
// a new unit axis. `broadcast`: dL/dz holds one element, read at element 0 wherever the window holds. This happens
// when the window holds one element, or for slice_bp when dL/dz is rank 0 (NDArray::assign broadcasts a scalar).
// `empty`: dL/dz holds no element, so nothing is read.
struct SliceWindowCall {
  std::vector<LongType> begin, stride, count;
  std::vector<int> dataAxisOf;
  bool broadcast = false;
  bool empty = false;
};
// `call` for the execution of `slot` whose live iArgs are `iArgs`, at the slot's described x and dL/dz shapes. Empty
// on success, else why: the native refusal, runtime control tensors (the named ADR-0194 follow-up), or a dL/dz whose
// shape is not the window's.
std::string resolveSliceWindowCall(const KernelSpec& row, const SlotDescriptor& slot, const std::vector<LongType>& iArgs,
                                   SliceWindowCall& call);
// Whether a dispatch admitted on `device` claims the kernel status record
// itself: the admitting engine binds device memory (LaneKind.h
// engineMemoryDomain) and this device is not the host (a DEVICE engine
// compiled for the host CPU binds host memory). False for an unrestricted
// coverage sample, which names no engine.
bool dispatchRecordsKernelStatus(const DeviceProfile& device);
// Appends the dispatch's STATUS_RECORD operand for producer `code` (a
// KERNEL_STATUS_* code, never OK): INT32 [KERNEL_STATUS_WORDS] with the
// reserved status-record id. A family whose program refuses an out-of-range
// request calls this when dispatchRecordsKernelStatus holds for its slot.
void appendKernelStatusRecord(RowDispatch& dispatch, int32_t code);
// -1 for GENERATOR, SHAPE_TABLE and BOUND_WORDS, otherwise the centrally decoded live IArg ordinal.
int runtimeStateIArgOrdinal(const RowDispatch& dispatch, size_t stateIndex);
// The ONE runtime-IArg projection (ADR-0126, ADR-0194): which of the dispatch's IArgs
// are runtime values (the sampling seed, the generated offset, the SHAPE_TABLE size
// arguments) and the class each keeps. compilationIArgs(dispatch, live) is this rule
// applied to `live`; a plan slot caches the rule (graph::SlotPhase), so applying the
// cached rule is compilationIArgs by construction. Plan segment keys, artifact keys and
// every backend's binding check identify IArgs through it and nothing else.
CompilationIArgRule compilationIArgRule(const RowDispatch& dispatch);
std::vector<LongType> compilationIArgs(const RowDispatch& dispatch, const std::vector<LongType>& live);
// The same rule over tArgs (CompilationIArgRule::applyTArgs): each BOUND_WORDS
// bound -> its ordinal, every other tArg unchanged.
std::vector<double> compilationTArgs(const RowDispatch& dispatch, const std::vector<double>& live);
// The EMISSION descriptor (ADR-0194 6c, ruling 62cfec07 Q1): positive sampling
// seed -> 1; context seed -> 0; generatedOffset -> 0 (compilationIArgs over the
// dispatch's own IArgs); each BOUND_WORDS bound tArg -> its ordinal
// (compilationTArgs). Immutable policy, types, other args and the REAL extents
// and strides survive unchanged, because emission reads them (a Vulkan carrier,
// every lane's text). Runtime IArg/tArg values never enter shader/artifact/plan
// identity, and positive STEP_SEED and context GENERATOR source classes remain
// distinct. Extents and strides enter keys and binding checks only through
// graph::canonicalBindingLayout (graph/CanonicalBindingLayout.h), under the
// compiled artifact's baked record -- never by changing this descriptor.
SlotDescriptor compilationSlotDescriptor(const RowDispatch& dispatch);
// Empty iff this live call preserves the compiled source class and immutable
// argument policy. Use before value refresh; a class/policy change requires a
// different compiled descriptor, never a stale scalar/generator binding.
std::string runtimeStateBindingRejection(const RowDispatch& dispatch, const std::vector<LongType>& liveIArgs);
// The same with the live tArgs: every tArg but the BOUND_WORDS bounds must
// equal the compiled one (compilationTArgs), and the live bounds must still be
// the ascending pair the row's tArg form requires.
std::string runtimeStateBindingRejection(const RowDispatch& dispatch, const std::vector<LongType>& liveIArgs,
                                         const std::vector<double>& liveTArgs);

// The rewindH steps one execution advances the plan-bound generator by:
// dispatch.randomDrawCount, or 0 for a LOCAL_ROOT_SEED row whose seed IArg
// is nonzero (native never touches the persistent generator then) and for a
// draw of zero elements (rewindH(0) is not a no-op, so it is skipped). The
// CUDA device advance (randomStateAdvance after the kernel, captured with
// it) takes exactly this count.
uint64_t runtimeStateAdvanceSteps(const RowDispatch& dispatch);

// Advances the plan-bound generator after one execution, in record order:
// the seed-argument reset first (when the row has one), then
// rewindH(runtimeStateAdvanceSteps(dispatch)) when that is nonzero.
void advanceRuntimeState(const RowDispatch& dispatch, graph::RandomGenerator& generator);

// How a dispatch's RUNTIME_STATE operand binds, decided from randomStateSource
// / randomSeedArgument / randomSeedValue / randomStreamSource (resolved once by
// the dispatcher) without constructing or advancing a draw generator:
//   LIVE     root and node are the plan-bound generator's own words;
//   RESET    root/node are applyRandomSeedArgument's target state, the
//            generator (seed, seed ^ 0xdeadbeef) maps them to; the reset
//            persists on the plan-bound generator (advanceRuntimeState);
//   DERIVED  RandomGenerator(rootSeed, seed): root is fixed; the node is the
//            seed IArg, or -- unseeded -- the plan-bound generator's live node
//            mapped by the constructor's rule (RandomGenerator::setNodeSeed: 0
//            becomes the default node), which a device lane applies with
//            buildDropoutStreamNodeWords. Never persisted.
// Words equal runtimeStateGenerator's for every field combination the
// dispatcher produces; any other combination fails closed with a reason.
// Read by the random family's stage hooks and by device runtime-state binding
// (GpuRuntimeStateBinding.cu), which never instantiates a lane; defined in
// impl/RandomStageHooks.cpp.
struct RandomBindingWords {
  RowDispatch::RandomStateSource source = RowDispatch::RandomStateSource::NONE;
  uint64_t root = 0;          // the draw generator's root state, unless rootLive
  uint64_t node = 0;          // its node state, unless nodeLive
  bool rootLive = false;      // the root is the plan-bound generator's (LIVE)
  bool nodeLive = false;      // the node is the plan-bound generator's (LIVE; DERIVED unseeded, mapped)
  int64_t resetSeed = 0;      // RESET: the seed advanceRuntimeState applies to the plan-bound generator
  uint64_t advanceSteps = 0;  // runtimeStateAdvanceSteps(dispatch)
  std::string reason;
  bool ok() const { return reason.empty(); }
};
RandomBindingWords randomBindingWords(const RowDispatch& dispatch);

// ---------------------------------------------------------------------------
// 3. Stages and fold order, derived centrally.
// ---------------------------------------------------------------------------

// The dispatches a program runs as, in launch order, with the scratch they
// exchange (KernelTemplates.h's KernelStages): reduceStagesOf, normStagesOf,
// kernelExprMapStagesOf, contractionStagesOf, ... chosen by `kind`. A lane
// whose values hold the whole space (LaneTableTraits::wholeSpace) runs the
// unstaged program: one stage, part -1.
KernelStages dispatchStages(const RowDispatch& dispatch, const LaneTableTraits& traits);
// Production consumers use the tables-aware form, dispatchStages(dispatch, tables)
// (RowDispatchTemplates.h, with every lane template): API regions are selected
// before the primitive translator's family/stage gate.

// The order a lane launches `stages` in: every stage once in declared order, except that each
// KernelStages::loops range runs its `trips` rounds in place (nested ranges inside their enclosing round).
// The expansion every launch-list stage-loop executor (LaneTableTraits::stageLoops: Triton, the reference
// interpreters) launches through; modules stay one per stage. Empty on success, else why the loops are not
// properly nested ranges of the stages.
std::string stageLaunchOrder(const KernelStages& stages, std::vector<size_t>& order);

// One entry of a staged program in declared order with its loops as brackets (stageLoopRegions): a stage
// (`index` into KernelStages::stages), or the opening / closing of a KernelStages::loops range (`index` into
// KernelStages::loops). Every stage appears exactly once; a loop's stages sit between its LOOP_BEGIN and its
// LOOP_END, nested loops inside their enclosing one.
struct StageLoopEvent {
  enum class Kind : int { STAGE = 0, LOOP_BEGIN = 1, LOOP_END = 2 };
  Kind kind = Kind::STAGE;
  size_t index = 0;
};

// The program's stages as stageLoopEvents for an executor that emits a stage loop as a region of its own
// module (LaneStageLoopRegion below: CPU-MLIR's scf.for). The same loop nesting stageLaunchOrder expands --
// one pick of the loop that opens at a stage serves both -- so a launch list and a region always repeat the
// same ranges. Empty on success, else why the loops are not properly nested ranges of the stages.
std::string stageLoopRegions(const KernelStages& stages, std::vector<StageLoopEvent>& events);

// Whether `Lane` emits a stage loop as one region of its own module: beginStageLoop(loop) opens the region
// between kernels (empty on success, else why it cannot) and endStageLoop() closes it. emitDispatch then
// emits every stage once, in declared order, inside its loops' regions; a lane without the pair that runs
// stage loops is an interpreter that executes each stage as it is emitted, in stageLaunchOrder.
template <typename Lane, typename = void>
struct LaneStageLoopRegion : std::false_type {};
template <typename Lane>
struct LaneStageLoopRegion<Lane, std::void_t<decltype(std::declval<Lane&>().beginStageLoop(
                                                 std::declval<const KernelStageLoop&>())),
                                             decltype(std::declval<Lane&>().endStageLoop())>> : std::true_type {};

// The actual execution order of a staged matmul program's parts and
// combines, as the same extended index matmulSequence/KernelStage::part use
// (a value < d.matmulParts.size() names that part, matmulParts.size() + c
// names matmulCombines[c], RowDispatch::matmulSequence's own doc above):
// `d.matmulSequence` itself when it is non-empty, otherwise the default
// order every part 0..matmulParts.size()-1 then every combine
// 0..matmulCombines.size()-1 -- the same order describeRowGraph
// (RowDispatchSelect.cpp) treats as "default" when deciding whether to set
// matmulSequence at all. The one decode dispatchStages (RowDispatchStages.cpp)
// and KernelSpecConsistency.cpp's crossCheckRowGraphs both read, so a
// sequenced program's real run order can never drift between what either
// one checks.
std::vector<int> matmulExecutionOrder(const RowDispatch& d);

// The association the stage's expanded REDUCE folds in (fills `order`;
// otherwise why no order reproduces native), from the row and the lane's
// declared fold order: nativeReduceOrder / nativeNormOrder /
// nativeNormParamOrder / nativeLossOrder / nativeKernelExprMapFoldOrder for
// DEVICE_BLOCK, nativeCpuReduceOrder for HOST_CHUNKS. A lane that EMITs
// REDUCE with its own primitive never asks.
std::string dispatchFoldOrder(const RowDispatch& dispatch, const LaneTableTraits& traits, const KernelStage& stage,
                              ReduceOrder& order);

// The slices one streamed invocation folds: always {1} (one row of the stage
// per invocation; KernelStage::rows invocations per stage). Lanes never
// choose it.
inline std::vector<LongType> dispatchLead() { return {1}; }

// Whether a MATMUL dispatch's K-loop EXPANDs CONTRACT on a lane
// (dispatchExpandsContract) and the one rule it and convolution's GEMM share
// (contractExpandsFor) read a lane's tables: RowDispatchTemplates.h.

// The operand geometry a program's contraction presents (ADR 0162): a WHOLE
// program's product and a TILE program's product over its tile are tiles; a
// ROW program folding across more than one invocation spreads each K tile over
// those invocations (ROW_LANES); any other program presenting positions or a
// one-invocation row contracts per output position.
inline ContractGeometry contractGeometryOf(const ProgramPresentation& presentation) {
  if (presentation.holds == ProgramHolds::WHOLE || presentation.holds == ProgramHolds::TILE)
    return ContractGeometry::TILES;
  if (presentation.holds == ProgramHolds::ROW && presentation.lanes > 1) return ContractGeometry::ROW_LANES;
  return ContractGeometry::POSITION_VECTORS;
}

// Optional lane capability (ADR 0162): a lane whose programs present 2-D
// tiles declares its ScheduleLimits (`static ScheduleLimits
// scheduleLimits()`, the same limits its kernel opening plans against) and
// reads a presented tile's coordinates (`Index tileOffsets(size_t axis)`:
// along tiled axis `axis`, each coordinate past the space's extent clamped to
// 0, times StageGeometry::tileStride(axis) -- the flat-position contribution
// of that axis; on a blocked [blocks, outer, inner] space axis 0 also carries
// the program's block base, and axis 2 is that base alone as a [1] vector).
// A lane without both never presents a tile.
template <typename Lane, typename = void>
struct LaneTileOffsets : std::false_type {};
template <typename Lane>
struct LaneTileOffsets<Lane, std::void_t<decltype(Lane::scheduleLimits()),
                                         decltype(std::declval<Lane&>().tileOffsets(size_t{0}))>> : std::true_type {};

// programPresentation<Lane>, the ProgramPresentation of one stage (ADR 0162) at admission and
// emission, is a lane template: RowDispatchTemplates.h.

// A positions sweep (DispatchIO::positions) inside a ROW program presents the
// sweep's `extent` positions; inside a POSITIONS program it runs the
// program's own position, so the presentation is unchanged.
inline ProgramPresentation sweepPresentation(const ProgramPresentation& enclosing, LongType extent) {
  if (enclosing.holds != ProgramHolds::ROW) return enclosing;
  ProgramPresentation sweep;
  sweep.holds = ProgramHolds::POSITIONS;
  sweep.positions = extent;
  return sweep;
}

// A leader region (DispatchIO::leader) holds its row's one position.
inline ProgramPresentation leaderPresentation(const ProgramPresentation& enclosing) {
  ProgramPresentation leader = enclosing;
  leader.leaderRegion = true;
  return leader;
}

// The type binding one stage of the program runs under: compute / storage /
// scalars of the dispatch, except an index pass, which compares the input's
// own storage, and a parameter-gradient stage, which rounds to that
// gradient's output type.
// `device` lets bindTypes pick a per-device representation (NNAPI's INT8 on
// an Edge TPU); it is the dispatch's slot.device.
struct LaneTypes {
  const KernelSpec* row = nullptr;
  DataType compute = DataType::UNKNOWN;
  DataType storage = DataType::UNKNOWN;
  std::vector<double> scalars;
  DeviceProfile device;
  // Per DispatchKernel input, the quantized storage it holds
  // (SlotOperand::quantFormat; NONE for every ordinary operand).
  std::vector<QuantFormat> inputQuantFormats;
  // The binding carries typed values unchanged; compute names their value
  // type but no arithmetic or conversion is permitted in this region.
  bool storageOnly = false;
  // The source storage of the one conversion a converting CAST pair runs
  // (CastStep::NARROW: dispatchLaneTypes for the dispatch's pair 0,
  // castPairTypes per pair); UNKNOWN for every other binding. compute then
  // names the type the lane holds the converted output in (castBoundCompute),
  // and that conversion is the region's only operation, which
  // TensorLaneTable::conversionRejection gates per (from, to). A lane whose
  // compute-type limit is an arithmetic limit reads it to admit a conversion
  // it has an exact vendor primitive for, keyed by (source, compute):
  // OpenVINO's x86_64 Convert into DOUBLE from HALF, an integer or BOOL
  // (OpenVinoExprLane::bindTypes).
  DataType conversionSource = DataType::UNKNOWN;
  // Every SCALAR_INTEGRAL value the bound program reads, in ordinal order (RowDispatch::integralScalars): exact
  // INT64 values a lane binds as runtime kernel arguments, never as constants of its IR.
  std::vector<LongType> integralScalars;

  // The element facts of the bound types, from the one ElementTypeTable
  // (ADR-0154): class, widths, signedness, BOOL's 8-bit storage / 1-bit truth.
  // Lanes read these instead of keeping their own DataType predicates.
  const ElementTypeInfo& computeInfo() const { return elementTypeInfo(compute); }
  const ElementTypeInfo& storageInfo() const { return elementTypeInfo(storage); }
  // How the lane holds an INTEGRAL compute type in an integer register
  // (integralHoldingOf): `oneBitTruth` is the lane's own representation fact
  // (a 1-bit integer exists), never a per-op choice.
  IntegralHolding integralHolding(bool oneBitTruth) const { return integralHoldingOf(compute, oneBitTruth); }
};
LaneTypes dispatchLaneTypes(const RowDispatch& dispatch, const KernelStage& stage);
// The types CAST pair `pair` binds (castBoundCompute over its output's
// storage): a several-pair CAST runs as one stage whose pairs each rebind
// their own types for admission and emission.
LaneTypes castPairTypes(const RowDispatch& dispatch, size_t pair);

// The ONE device type admission every type binding passes (next to
// admitKernelExpr): the device's arithmetic / storage capabilities for the
// bound compute and storage (deviceTypeRejection) and its float environment
// (floatEnvironmentRejection). Empty, or why `laneName` cannot hold the types
// on `device`. Lanes never call it: bindLaneTypes applies it centrally.
inline RouteVerdict laneTypesRejection(const LaneTypes& types, const DeviceProfile& device, const char* laneName) {
  const DataType compute = types.storageOnly ? DataType::UNKNOWN : types.compute;
  RouteVerdict reason = deviceTypeRejection(device, compute, types.storage, laneName);
  if (reason.empty() && !types.storageOnly)
    reason = RouteVerdict(floatEnvironmentRejection(device, types.compute, types.storage, laneName))
                 .classifiedAs(RouteCause::DEVICE_LIMIT);
  return reason;
}

// The LaneTypes of an integer position region entered from `ambient`, the types a lane is bound to: the
// same types with compute `type`. The region carries positions, not the row: the row, its scalars and
// its conversion source are dropped and the binding is arithmetic, never storage-only; storage, device and quantized input
// formats are kept. The one derivation indexRegionOf (the region every lane binding records), the
// dispatcher's positionRegion and the program-primitive table's walk of an expanded BELOW / OFFSET share.
inline LaneTypes indexRegionTypes(const LaneTypes& ambient, DataType type) {
  LaneTypes types = ambient;
  types.row = nullptr;
  types.compute = type;
  types.storageOnly = false;
  types.conversionSource = DataType::UNKNOWN;
  types.scalars.clear();
  return types;
}



// bindLaneTypes<Lane> (the one central type binding: device admission through laneTypesRejection,
// then the lane's own bindTypes) and indexRegionOf<Lane> are lane templates: RowDispatchTemplates.h.

// ---------------------------------------------------------------------------
// 4. Admission: does a lane's table translate every primitive the program
//    reaches.
// ---------------------------------------------------------------------------

// The lane-table admission itself -- admitDispatch(lane, tables, dispatch) and
// the operand-storage check it runs first, operandStorageRejection -- is a lane
// template: RowDispatchTemplates.h. The central facts below are what it reads.

// The structural decline prefixes lane templates and family hooks stamp, kept
// in this vocabulary (like kLaneTableWidenPrefix in KernelTemplates.h and
// kLaneComputeTypeGatePrefix in KernelExprEmitter.h) because their reader,
// classifyLaneCoverageCause (KernelLaneCoverage.cpp), never instantiates a lane.
//
// Marks operandStorageRejection's roundedOutputRejection decline (one shared
// function every lane's output-storage admission reaches) so
// classifyLaneCoverageCause classifies it LANE_ROUNDING:HELD_WIDE by this one
// structural prefix, never by re-matching the free-form wording that follows
// it. The mechanism is the lane's declared roundedOutputCarrier/holdsRoundedOutput
// held-wide rule, which only a contraction's output is subject to
// (operandStorageRejection), never the row or dtype that happened to probe it.
inline const char* kLaneRoundingHeldWidePrefix = "LANE_ROUNDING:HELD_WIDE: ";

namespace carried {
// Marks carriedReason's return value (CarriedStageHooks.h, impl/CarriedStageHooks.cpp)
// so classifyLaneCoverageCause classifies every carried-region decline
// LANE_CARRIED_REGION:<KIND> -- RECURRENT_SCAN, DENSE_RECURRENCE,
// TRIANGULAR_SOLVE or EINSUM, read off the prefix itself, never a second
// hardcoded list -- by this one structural prefix, never by re-matching each
// lane's own free-form wording. The mechanism is the lane's
// carriesRegion<Lane>()/carriesDenseRecurrenceRegion<Lane>() shape (streamed
// index/value bridge, or a TensorizedCarriedRegionProvider for a whole-tensor
// lane), never the row that happened to need it.
inline const char* kLaneCarriedRegionPrefix = "LANE_CARRIED_REGION:";
}  // namespace carried

// Empty when output `output` of `dispatch` is, in eager execution, one value
// computed in the floating `wide` and rounded once into its narrower storage
// at the store (TensorLaneTable::holdsRoundedOutput): `wide` is the
// computation type and no intermediate rounds to storage first. Asked of a
// contraction only, the one program kind whose emission holds the wide value
// (operandStorageRejection): proven for a single contraction (MATMUL,
// including the part of a staged matmul_bp/lora-style program that writes
// `output` directly -- RowDispatch.cpp's matmulPartWritingOutput). An output a
// staged contraction's combine stage (rather than one of its parts) writes
// answers why not.
std::string roundedOutputRejection(const RowDispatch& dispatch, size_t output, DataType wide);

// ---------------------------------------------------------------------------
// 5. Emission and the ONE per-lane interface.
// ---------------------------------------------------------------------------
//
// A lane type `Lane` provides exactly this, and nothing else:
//
//   (a) its tables: one `const KernelLane<Lane>& xKernelLane()` accessor over
//       separately-owned static ExprLaneTable / TensorLaneTable (KernelLane
//       refuses temporaries) carrying its LaneTableTraits, registered once
//       with registerLaneTables (section 6). The ExprOp / TensorOp
//       statements in those tables are the lane's whole translation.
//
//       Whole-tensor lanes additionally declare on their Lane type:
//         static constexpr bool wholeSpace = true;
//       This compile-time Value-space contract must equal traits.wholeSpace.
//       Only streamed lanes implement row/leader/positions/index arithmetic
//       and per-invocation scratch; whole lanes are not shimmed to that API.
//
//   (b) the ExprLaneTable lane concept (KernelExprEmitter.h):
//         using Value = ...;  using Index = ...;   (Index may be Value)
//         Lane();                       default-constructible admission lane:
//                                       no builder, no IR, no device
//         int inputCount() const;  int scalarCount() const;
//         int integerWidth() const;
//         void bind(const ExprGraph& graph, std::vector<Value> inputs);
//
//   (c) ONE graph binding. The walk rebinds the graph being walked through
//       detail::ExprGraphScope -> `const ExprGraph* bindExprGraph(const
//       ExprGraph* graph) const` (returns the previous graph). A lane that
//       inspects sibling nodes reads the graph ONLY from that binding; it
//       never keeps its own graph pointer that can diverge from the walk.
//
//   (d) ONE type binding:
//         std::string bindTypes(const LaneTypes& types);
//       row / compute / storage / scalars -> the lane's own types. Empty, or
//       why the lane holds no such types (that answer is admission's). The
//       scalars always come from LaneTypes::scalars (RowDispatch::scalars).
//
//   (e) signature / module begin and end, exactly one kernel per emitted
//       stage:
//         std::string beginKernel(const DispatchKernel& kernel,
//                                 const KernelStage& stage,
//                                 const std::vector<KernelScratch>& scratch);
//         void endKernel();
//       The kernel's arguments, in order: kernel.inputs, kernel.outputs,
//       then the stage's scratch (stage.scratch, indices into `scratch`).
//       Empty, or why the lane cannot open it (admission's answer, never a
//       fallback). The kernel runs stage.rows invocations:
//         stage.lanes > 0  each invocation is one row, folded by stage.lanes
//                          cooperating lanes; row() is the row.
//         stage.lanes == 0 one invocation per position; row() IS that
//                          position, and positions(extent, body) runs
//                          body(row()) exactly once (extent is the stage's
//                          row count, already covered by the launch).
//       A lane with no launch (one that executes as it is driven) declares
//       runInvocations(rows, body) instead and runs the stage body once per
//       invocation (RowDispatchTemplates.h runStageInvocations).
//
//   (f) bindSlot: the kernel's arguments -> lane values.
//         void bindSlot(const DispatchKernel& kernel);
//       Binds the open kernel's argument values. After it, loadTensor(i, .)
//       addresses kernel.inputs[i] and storeTensor(k, ., .)
//       kernel.outputs[k].
//
//   (g) ONE load and ONE store, in each argument's own index space:
//         Value loadTensor(int input, const std::vector<Index>& coords);
//         void storeTensor(int output, const std::vector<Index>& coords,
//                          const Value& value);
//       `coords` are logical coordinates in that argument's own shape, always
//       in [0, shape[d)) (never a range's internal edge). A lane addresses
//       through stridedElementOffset (section 5a below): the lane's own
//       Index arithmetic ((i): multiply, add, constant), never a hand-rolled
//       sum -- there is no second addressing path. On a wholeSpace lane an
//       empty `coords` is the whole tensor.
//       storeTensor writes only inside the OUTPUT's own shape: the bound is
//       kernel.outputs[output].elements(), never a data operand's count.
//       Every store guards that bound with coordinatesInside (section 5a), a
//       per-axis check -- a flat-index bound alone is unsound (a [2, 4]
//       output accepts the out-of-range coordinate (0, 5): its flat index 5
//       is still < 8).
//       `value` is already in that output's storage type. loadTensor and
//       storeTensor never see a range's internal edges: the dispatcher
//       forwards those itself (DispatchIO below).
//
//   (h) the stream binding every READ / TAKE / CHUNK statement loads
//       through:
//         void bindStream(int stream,
//                         std::function<Value(Index position, char order)> load);
//       The dispatcher binds every stream a template walk reads before the
//       walk. The lane's READ / TAKE statements call the bound loader with
//       the flat index of the element in that stream's `order`
//       linearization (TensorTokenArgs::order); its CHUNK statement calls it
//       with the position along the fold ('c'). A lane implements READ /
//       TAKE / CHUNK ONLY through these loaders, which reach its one
//       loadTensor (or a forwarded internal edge); never a second load path.
//       On a wholeSpace lane the loader ignores `position` and returns the
//       whole operand.
//
//   (i) the index arithmetic the central coordinate programs address
//       through:
//         Index row();  Index constant(LongType v);
//         Index add(Index, Index);  Index subtract(Index, Index);
//         Index multiply(Index, Index);  Index divide(Index, Index);
//         Index remainder(Index, Index);  Index less(Index, Index);
//         Index select(Index condition, Index a, Index b);
//
//   (j) the schedule regions:
//         void positions(LongType extent, const std::function<void(Index)>& body);
//       iterates [0, extent) within the current row (stage.lanes > 0: the
//       positions spread across the row's lanes). The lane's MAP position
//       -- the index its READ / OFFSET / POSITIONS statements address from
//       -- is the `at` handed to the innermost enclosing body; outside any
//       positions body it is row(). (stage.lanes == 0: see (e).)
//         void leader(const std::function<void()>& body);
//       runs body on exactly one lane of the current row. When
//       stage.lanes > 1 the lane emits a row-scope barrier AFTER the region,
//       so its stores and scratch writes are visible to every lane of the
//       row; with stage.lanes <= 1 it runs unconditionally. That barrier is
//       the only implicit one: every other cross-lane value moves through
//       TensorOp tokens (BROADCAST, REDUCE, CONTRACT) whose statements own
//       their synchronization.
//
//   (k) scratch, passed as kernel arguments after the outputs:
//         Value loadScratch(int scratch, Index element);
//         void storeScratch(int scratch, Index element, const Value& value);
//       `scratch` indexes stage.scratch (the stage's bound scratch, in
//       order); `element` is a flat element index into that scratch's
//       KernelScratch::elements of KernelScratch::type.
//
//   (l) the kernel status record, on a DEVICE-memory lane
//       (LaneKernelStatus, KernelLaneTables.h):
//         void recordKernelStatus(const Value& refuse, int32_t code,
//                                 const Value& position, const Value& limit);
//       claims the record bound at DispatchKernel::statusRecordInput for
//       every live presented element whose `refuse` holds, through the
//       record's first-claim protocol (CAS word 0 from OK to CLAIMED, store
//       words 1-4, then release-publish `code`); later claims leave the
//       first in place. The statement writes nothing else.
//
// The dispatcher drives every template itself; the lane never sees a row's
// category, never picks a template, a stage, an order, a lead, a type, an
// output conversion or a fusion. Emission repeats admission of every stage
// first; an unadmitted dispatch reaching emission is an error (THROW), never
// permission to run natively.

// The kernel one stage opens: its arguments, decided by the dispatcher. For
// one slot, its inputs and outputs; for a range, the range's external inputs
// and the outputs it must publish (internal edges are not arguments).
struct DispatchKernel {
  std::string name;                  // member row names, '+'-joined
  std::vector<SlotOperand> inputs;   // loadTensor(i, .) arguments
  std::vector<SlotOperand> outputs;  // storeTensor(k, ., .) targets
  // Backend artifact-cache keys must include this for mapped regions. Empty
  // on the primitive path; includes route, ABI, all projections and profile.
  std::string programFingerprint;
  // ADR-0194: the kernel input holding the kernel's SHAPE_TABLE (-1: none)
  // and its layout, whose records name the kernel's tensor arguments (its
  // tensor inputs, then its outputs, in kernel numbering; for one dispatch the
  // slot's inputs 0 .. slot inputs - 1, then its outputs). A lane that declares
  // argumentExtent reads those operands' extents and strides from it
  // (section 5a, readKernelShapeTable).
  int shapeTableInput = -1;
  RuntimeShapeTableLayout shapeTableLayout;
  // The table argument words one member owns (ADR-0194 R2), as argument ordinals: [start, end), its
  // shapeTableIArgs sizes first, then from `integralScalars` on one word per SCALAR_INTEGRAL source
  // (RowDispatch::integralScalarSources) in ordinal order. One entry per member in member order (one for a
  // dispatch) when the kernel carries a table, empty otherwise. Members own consecutive spans, so a range's one
  // table holds every member's words once; a lane reads the emitted member's (activeRangeMember).
  struct MemberArgumentWords {
    size_t start = 0;
    size_t integralScalars = 0;
    size_t end = 0;
  };
  std::vector<MemberArgumentWords> memberArguments;
  // One entry per RUNTIME_STATE input, in kernel-input order (they follow
  // every tensor input): the range member that declares it and its ordinal in
  // that member's RowDispatch::runtimeState. Every lane binder reads this one
  // map to stage runtimeStateBytes(members[member], state, ...) for the
  // argument; for one dispatch, member is 0 and state is the ordinal.
  // member == kRangeShapeTable (state too) names a range's one SHAPE_TABLE (ADR-0194 R1, appendRangeShapeTable):
  // its bytes are rangeShapeTableBytes over every member, never one member's runtimeStateBytes.
  struct RuntimeStateSource {
    static constexpr int kRangeShapeTable = -1;
    int member = 0;
    int state = 0;
    bool rangeShapeTable() const { return member == kRangeShapeTable; }
  };
  std::vector<RuntimeStateSource> runtimeStateSources;
  // The kernel input holding the device's kernel status record
  // (RowDispatch::kernelStatus, role STATUS_RECORD; -1: none). The lane binds
  // it to its device's record, never to a plan array; it is not a
  // RUNTIME_STATE input, so runtimeStateSources names no source for it.
  int statusRecordInput = -1;
};

DispatchKernel dispatchKernelOf(const RowDispatch& dispatch);
// (The tables-aware dispatchKernelOf(dispatch, tables), which sets
// programFingerprint, is a lane template: RowDispatchTemplates.h.)

// The central admission facts admitDispatch / admitDispatchRange check
// before any template (RowDispatch.cpp):
//  - why `device` cannot hold or compute every operand's type, or read an
//    operand's quantized storage (DeviceProfile::holdsStorage / computesIn /
//    readsQuantFormat); empty when it can. A storage the device's list withholds
//    declines as DEVICE_LIMIT, naming FP64 / INT64 / FP16 for a DOUBLE / 64-bit
//    integer / HALF the device lacks the arithmetic for (storageNotHeldText);
RouteVerdict dispatchDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);
//  - the same for a member the lane hands whole to one resolved API mapping
//    (admitSlot's mapped route): the operands' storage, and the compute type
//    of the mapped call itself (dispatchLaneTypes over mappedProgramStages --
//    what the lane binds for it). The translated schedule's own computes (a
//    convolution's INT64 position domain, accumulator and epilogue; a position
//    program's index type) are not asked: the vendor entry runs the region and
//    the lane walks none of those stages;
RouteVerdict mappedCallDeviceRejection(const RowDispatch& dispatch, const DeviceProfile& device);
//  - why one kernel's working set -- the sum of length x element size over
//    every member output (inputs count 0, the Hexagon TCM estimate) --
//    exceeds device.fusedWorkingSetBytes ("the estimated working set of <N>KB
//    exceeds the <M>KB <device> capacity"); empty when it fits or the bound
//    is 0 (unbounded). `outputs` are every member's SlotDescriptor outputs;
std::string dispatchWorkingSetRejection(const std::vector<SlotOperand>& outputs, const DeviceProfile& device);
//  - why a lane with `traits` cannot run the stages' lane widths: a
//    HOST_CHUNKS lane folds each row on one invocation (lanes <= 1).
std::string dispatchStageWidthRejection(const KernelStages& stages, const LaneTableTraits& traits);
//  - why `dispatch` has an OUTPUT operand with a zero stride on an axis of
//    shape > 1 (ADR-0141 "One strided element address"): a broadcast output
//    view, where every lane's loadTensor/storeTensor contract (every store
//    inside the OUTPUT's own shape) means concurrent writes to the one
//    element the zero stride collapses onto race. Names the operand and axis;
//    empty when every output is safe to write through. Asked once per slot,
//    by dispatchSlot / dispatchRowGraph (RowDispatchSelect.cpp): a refused
//    slot describes no program, so every lane -- JIT or whole-tensor, census
//    or planner -- declines it as NO_PROGRAM before reading its own tables,
//    and no lane asks it again (ADR-0201 deletion log). JIT execution and the
//    vendor delegation path keep their own checks (JitGraphBackendCommon.cu,
//    VendorAdmission.cpp), which run at a different time (JIT: execute;
//    vendor: its own pre-call check).
std::string broadcastOutputRejection(const RowDispatch& dispatch);
// The text the storage half of dispatchDeviceRejection / mappedCallDeviceRejection declines with
// ("device <id> does not hold storage <T>"): the one phrasing a backend that retries on that
// decline matches (MlxGraphBackend.cpp), never a copy of it.
std::string storageNotHeldText(const DeviceProfile& device, DataType type);
// Why `device` holds no `type` as storage: its storageTypes list withholds it, or `type` is UNKNOWN. A
// DEVICE_LIMIT decline with storageNotHeldText that also names the capability a DOUBLE (FP64), a
// 64-bit integer (INT64) or a HALF (FP16) the device lacks the arithmetic for; empty when it holds it.
RouteVerdict storageHeldRejection(const DeviceProfile& device, DataType type);
// The native-region answer to an operand (input, output or runtime state) of a known type that
// `device`'s storage list does not hold: host memory holds every type, so a lane that hosts native
// regions over a device that does runs the slot's own native op as one region (SUPPLY_PRECISION,
// naming the type and `laneName`) where the storage half of dispatchDeviceRejection declines. Empty
// when `device` holds every typed operand. The caller asks only on such a lane and device (admitSlot).
RouteVerdict unheldOperandSupply(const RowDispatch& dispatch, const DeviceProfile& device, const char* laneName);
// ADR-0142's profitability floor, central for every lane folding on the
// host (LaneFoldOrder::HOST_CHUNKS, where the native op runs the same
// arithmetic on the same cores): a range of fewer than 2 members runs native
// unless the lane declares LaneTableTraits::loneRangesProfitable (its backend
// runs its own vendor kernels, not native's arithmetic), it is a lone
// RANDOM_GENERATION member (issue #118), or admission asks
// for capability only (GraphBackendRequest::capabilityOnly: a pinned segment,
// or the partitioner's range-lead question). The same exception holds for a
// range the lane computes no member of (`laneComputesMember` false: every
// member is a native region, the member's own native op hosted in the lane's
// segment so that a range the lane does compute stays whole). Such a range is
// a native range and placement leaves it to the native ops (ADR-0168 section
// 8), unless the caller selects the lane for it and so asks for the hosting.
std::string dispatchProfitabilityRejection(const std::vector<RowDispatch>& members, const LaneTableTraits& traits,
                                           bool capabilityOnly, bool laneComputesMember);
// The K-tile and expansion a MATMUL dispatch's streamed CONTRACT runs with:
// tile 1 when expanded (native's ascending-K chain), else the largest power
// of two <= min(K, LaneTableTraits::kMaxContractTile).
ContractOrder dispatchContractOrder(const RowDispatch& dispatch, bool expand);
// The same, capped by the lane's own declared K-tile: a lane whose contraction
// primitive folds exactly `contractTile` K positions per round never runs a
// wider tile than it declared (LaneTableTraits::contractTile, the shared
// per-backend tiling geometry -- one design, every backend that tiles matmul
// declares its own bound through it, never a per-backend table).
ContractOrder dispatchContractOrder(const RowDispatch& dispatch, bool expand, const LaneTableTraits& traits);
// The K-tile half of the same central rule, independent of RowProgramKind: tile 1 when expanded,
// else the largest power of two <= min(k, LaneTableTraits::kMaxContractTile), capped by the
// lane's own declared contractTile. dispatchContractOrder (MATMUL) and convolution's groups==1
// GEMM (RowDispatchTemplates.h) both resolve their ContractOrder's tile through this. An EMITted
// tile is raised to the lane's minContractTile and to minContractTileBytes over the narrowest
// operand of the `requested` tuples.
ContractOrder contractOrderFor(LongType k, bool expand, const LaneTableTraits& traits,
                               const std::vector<ContractSignature>& requested = {});
// The kernel input a contract's plan source names, and the kernel output a
// contract's plan output slot names (dispatchSlot's one-slot numbering:
// source i is input i, output k is slot inputs.size() + k); -1 when outside.
int dispatchInputOf(const RowDispatch& dispatch, int planSource);
int dispatchOutputOf(const RowDispatch& dispatch, int planOutputSlot);

// Emission over a lane (emitDispatchStage: one stage; emitDispatch: every
// stage in launch order) is a lane template: RowDispatchTemplates.h.

// ---------------------------------------------------------------------------
// 5b. Ranges: multi-slot fusion, decided centrally.
// ---------------------------------------------------------------------------

// Where one member input of a range comes from: a kernel argument, or an
// internal edge -- output `output` of earlier member `member`, consumed only
// inside the range and not a segment output, so it is forwarded as a value
// and never stored.
struct RangeSource {
  int argument = -1;
  int member = -1;
  int output = -1;
  // A staged matmul part's scratch-bound role (RowDispatch::matmulCombines'
  // sibling mechanism for MatmulAddressing::leftInput / rightInputs /
  // paramInputs, wired only by emitMemberStage's matmulPartOf branch): >= 0
  // names a plan-owned scratch ordinal DispatchIO::read/write reads/writes
  // through lane.loadScratch/storeScratch instead of lane.loadTensor/
  // storeTensor, using `scratchShape` (always dense/C-contiguous -- the
  // program's own intermediate, never a view) to fold the caller's per-axis
  // coords into that buffer's flat offset. -1 (default) for every ordinary
  // real-argument or internal-edge source, unchanged.
  int scratch = -1;
  std::vector<LongType> scratchShape;
  // ADR-0156 v3: a staged part's operand role that names a sibling node's
  // real output directly (matmulOperandIsRealOutput's own encoding) rather
  // than scratch -- the resolved PHYSICAL target `wiring.outputs` already
  // carries for that output (RowDispatchTemplates.h's emitMemberStage
  // builds this the same way it builds `scratch` above, never re-deriving
  // it from `argument`). -1 (default) for every other source, unchanged.
  int realOutput = -1;
  // ADR-0141 "A storage-view operand" across a staged program's scratch: the type a value crossing this scratch edge
  // is reinterpreted to, bit for bit (never converted), when the part operand reading or writing the ordinal is a
  // storage view of it at another type (stagedScratchEdgeRetypes): on a read, the consumer operand's view type; on a
  // write (a result sink), the ordinal's own type. DataType::UNKNOWN (the default) for every other edge, which the lane
  // reads and writes at the ordinal's own type. DispatchIO performs it through the lane's retypeScratch
  // (HasScratchRetype, LaneTableTraits::retypesScratchStorage); dispatchStages declines it on a lane without one.
  DataType scratchRetype = DataType::UNKNOWN;
  bool internal() const { return member >= 0; }
  bool scratchBound() const { return scratch >= 0; }
  bool outputBound() const { return realOutput >= 0; }
};

// The central fusion decision for a range of dispatches (in plan order).
// A range chains only when the dispatcher proves it:
//   - every member is a MAP over the same index space, each internal edge
//     read with identity alignment (the consumer reads the edge at the
//     position it is at), one unstaged positions program; or
//   - one REDUCE or MATMUL (CONTRACT) producer followed only by MAP members
//     whose index space is the producer's output and whose internal edges
//     are read with identity alignment: the MAP epilogue runs where the
//     producer stores (row-indexed producers: one output element per row).
// Anything else does not chain: `rejection` says why and the range splits.
struct DispatchRangePlan {
  std::string rejection;
  DispatchKernel kernel;
  // inputs[m][i]: where member m's tensor input i comes from.
  std::vector<std::vector<RangeSource>> inputs;
  // outputs[m][k]: the kernel output member m's output k stores to, or -1
  // for an internal edge.
  std::vector<std::vector<int>> outputs;
  // -1 MAP chain; otherwise the producer member whose stages the range runs.
  int producer = -1;
  bool ok() const { return rejection.empty(); }
};

// Plans the range. `segmentOutputs` holds the SlotOperand::id of every
// member output read after the range (or by the caller); every other
// member output consumed inside the range is an internal edge.
DispatchRangePlan planDispatchRange(const std::vector<RowDispatch>& members,
                                    const std::vector<LongType>& segmentOutputs);

// ADR-0194 R1/R5: a range's one SHAPE_TABLE, when any member carries one. Its records name the range kernel's
// tensor inputs (which precede its runtime operands) then its outputs, in kernel numbering -- an internal edge is no
// argument and has no record -- and its argument words are each member's (shapeTableArgumentCount), in member
// order, at DispatchKernel::memberArguments. Its width class covers the described words, and is WIDE when any
// member's own table is. Appends the operand after the plan's other runtime operands (a RuntimeStateSource named
// kRangeShapeTable) and resolves each member's own SHAPE_TABLE input to it. Nothing when no member carries one.
void appendRangeShapeTable(const std::vector<RowDispatch>& members, DispatchRangePlan& plan);
// The range table's bytes for one execution: the records from the kernel's described operands (offset 0, as
// shapeTableBytes), each member's argument words from `liveIArgs[m]`, that member's live iArgs. Throws when a word
// does not fit a NARROW table (never truncated) or the spans do not describe `members`.
std::vector<uint8_t> rangeShapeTableBytes(const std::vector<RowDispatch>& members, const DispatchKernel& kernel,
                                          const std::vector<std::vector<LongType>>& liveIArgs);

// Why `members` (one RowDispatch per slot of a range, in slot order) hold one
// value at two storage types, or empty when none does (ADR-0141 "A
// storage-view operand"). One SlotOperand::id names one value across the
// members' operands: a producer's output with each reader's input, or the
// several readers of one source. Two operands of one id whose (type, liveType)
// differ, at least one of them a view, are a retype edge. Operands that differ
// with no view on either side are not retypes and are not reported (an index
// read's INT32 over an INT64 array). admitDispatchRange asks this for a lane
// that does not declare LaneTableTraits::retypesStorageViewsInRange.
std::string storageRetypeEdgeRejection(const std::vector<RowDispatch>& members);

// The staged-program counterpart (ADR-0141 "A storage-view operand"): a part operand bound to a scratch ordinal or
// parent real operand/output held at `held` crosses that edge as a storage retype (RangeSource::scratchRetype /
// outputRetypes) when the operand is a storage view (liveType set) at a type other than `held` -- unless the two are
// integers of one width, whose plain conversion already wraps exactly as it reinterprets (ConversionCompositions.h's
// ConversionLane::convert), so admission needs nothing of a !retypesScratchStorage lane (while HasScratchRetype lanes
// still emit retypeScratch across same-width integer views in emitMemberStage so signedness relabels reach tokens).
bool stagedScratchEdgeRetypes(const SlotOperand& operand, DataType held);
// Why the staged program `d` cannot run for one of its parts' scratch edges, or empty when it can: an edge
// stagedScratchEdgeRetypes names whose two types differ in width (a storage view never changes width), or, when
// `laneRetypesScratch` is false (LaneTableTraits::retypesScratchStorage), any edge stagedScratchEdgeRetypes names.
// The edges are every part's scratch reads (both operand layouts emitMemberStage binds) and its row-call result
// sinks. dispatchStages asks it for every staged plan; a nested staged part answers through its own plan.
std::string stagedScratchRetypeRejection(const RowDispatch& d, bool laneRetypesScratch);
// Whether any scratch edge of `d`'s parts is one stagedScratchEdgeRetypes names (the ROW_GRAPH coverage candidates).
bool stagedScratchRetypes(const RowDispatch& d);

// The stages the chained range runs as (the producer's, or the MAP chain's
// one positions stage).
KernelStages dispatchRangeStages(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan,
                                 const LaneTableTraits& traits);
// Member `member`'s own stages (dispatchStages) with every SHAPE_TABLE row extent renamed to the range kernel
// argument holding the same extent (ADR-0194 R1): the stages a range emits that member from, its row space read
// from the range kernel's table, which numbers its arguments its own way (planDispatchRange). dispatchRangeStages
// is this for the scheduled member.
KernelStages dispatchRangeMemberStages(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan,
                                       const LaneTableTraits& traits, size_t member);

// A range's admission and emission over a lane (admitDispatchRange,
// emitDispatchRangeStage, emitDispatchRange) are lane templates:
// RowDispatchTemplates.h.

// The central range-merge score (ported from the Triton-only FusionScoring):
// the benefit of compiling `members` as one kernel instead of separately,
// from the plan alone: + 10 per MB of intermediate bytes that become
// internal edges, + 15 per eliminated launch (us), - (ops - 256) * 0.1 op
// pressure past 256 members, + 40 when a CONTRACT or NORM program is
// followed by a MAP program. Zero when the range does not chain, or when
// Environment::tritonFusionScoring() is off (then every chainable range
// merges). Lanes never score.
double scoreDispatchRange(const std::vector<RowDispatch>& members, const DispatchRangePlan& plan);

// Representation-only bridge between scalar integral expression values and
// addressing SSA. No arithmetic, narrowing, op selection or buffer access.
// Unified-representation lanes use identity; split lanes expose both exact
// scalar conversions (and reject nonscalar/nonintegral values themselves).
template <typename Lane, typename = void>
struct HasSplitIndexBridge : std::false_type {};
template <typename Lane>
struct HasSplitIndexBridge<Lane, std::void_t<
    decltype(std::declval<Lane&>().valueFromIndex(std::declval<const typename Lane::Index&>())),
    decltype(std::declval<Lane&>().indexFromValue(std::declval<const typename Lane::Value&>()))>> : std::true_type {};
template <typename Lane>
struct LaneIndexBridge {
  static constexpr bool available = std::is_same<typename Lane::Value, typename Lane::Index>::value ||
                                    HasSplitIndexBridge<Lane>::value;
  static typename Lane::Value value(Lane& lane, const typename Lane::Index& index) {
    if constexpr (std::is_same<typename Lane::Value, typename Lane::Index>::value) return index;
    else return lane.valueFromIndex(index);
  }
  static typename Lane::Index index(Lane& lane, const typename Lane::Value& value) {
    if constexpr (std::is_same<typename Lane::Value, typename Lane::Index>::value) return value;
    else return lane.indexFromValue(value);
  }
};

// Optional lane capability: storeTensor's write sink is always an output
// argument (slotWiring's wiring.outputs is 0-based among outputs only,
// DispatchIO::write); a lane that also implements storeInputTensor(int
// input, coords, value) can additionally write through an in-place-written
// INPUT argument (DispatchIO::writeInput) -- the same flat [inputs...,
// outputs...] kernel argument ordering every ExprOp::INPUT_GATHER-admitting
// lane already binds for loadTensor, just without the +numInputs offset
// storeTensor's own output path adds. Gated like LaneIndexBridge: a row
// whose family calls writeInput must check this before admitting on a
// lane that lacks it (KV_SCATTER_DYNAMIC, KvCacheStageHooks.h).
template <typename Lane, typename = void>
struct HasInputWrite : std::false_type {};
template <typename Lane>
struct HasInputWrite<Lane, std::void_t<decltype(std::declval<Lane&>().storeInputTensor(
    0, std::declval<const std::vector<typename Lane::Index>&>(), std::declval<const typename Lane::Value&>()))>>
    : std::true_type {};
// IR-free admission lanes declare the compiler's mutable-argument contract;
// their emission probe still checks the corresponding compiler implementation.
template <typename Lane, typename = void>
struct MutableArgumentMetadata : std::false_type {};
template <typename Lane>
struct MutableArgumentMetadata<Lane, std::void_t<decltype(Lane::mutableTensorArguments)>>
    : std::bool_constant<Lane::mutableTensorArguments> {};
// HasOutputRead<Lane> now lives in KernelTemplates.h, beside LaneWholeSpace:
// LaneTableTraits::outputReadBack (KernelLane's constructor) needs the same
// trait from a context that only has the Lane type (never a RowDispatch),
// and KernelTemplates.h is the lower header RowDispatch.h already includes,
// so defining it there (not here) is what lets both sides see one trait
// instead of two independently-typed copies of the same SFINAE check.
template <typename Lane>
struct LaneInputWrite {
  static constexpr bool available = MutableArgumentMetadata<Lane>::value ||
                                    (HasInputWrite<Lane>::value && HasOutputRead<Lane>::value);
};

// ---------------------------------------------------------------------------
// 5a. The one strided element address (ADR-0141 "One strided element
//     address"). Two OPTIONAL per-lane hooks stridedElementOffset detects the
//     same way HasSplitIndexBridge detects valueFromIndex/indexFromValue
//     above; neither is part of the mandatory section 5 lane concept. In
//     both, `argument` is the flat kernel-argument ordinal (kernel.inputs
//     then kernel.outputs, contract (e) / (f)).
//
//   Index argumentStride(int argument, int axis);
//     A run-time stride, used INSTEAD of operand.strides[axis] for every
//     axis stridedElementOffset does not skip. NVRTC/PTX lanes resolve it
//     later; today only the reference lane's dense-C authority uses it
//     (ReferenceKernelLane.cpp), deliberately ignoring the operand's own
//     possibly-stale SlotOperand::strides.
//   Index argumentBase(int argument);
//     A bias Index added once, last, after every axis term. Vulkan's offset
//     word resolves it later; today only the CPU-MLIR lane uses it
//     (CpuKernelExprLane.cpp), as constant(-stridedSpanOf(...).low) -- the
//     FusedKernelAbi pointer bias, read from the kernel side instead of
//     recomputed as a private sum.
//   Index argumentExtent(int argument, int axis);
//   bool runtimeExtents(int argument);
//     ADR-0194, a pair (HasArgumentExtent). runtimeExtents is true when the
//     open kernel's SHAPE_TABLE holds `argument`'s record
//     (DispatchKernel::shapeTableInput; the lane reads the records once at
//     its kernel's entry with readKernelShapeTable). For such an argument
//     coordinatesInside's operand form compares against argumentExtent
//     instead of operand.shape, and stridedElementOffset keeps every axis:
//     a unit extent is a value of the call, not a constant of the text. A
//     lane declaring the pair declares argumentStride too, and returns the
//     table's stride for such an argument.
//   bool runtimeStrides(int argument);
//     ADR-0194, optional (HasRuntimeStrides), meaningful only beside
//     argumentStride. False when `argument`'s argumentStride is the plan's
//     own literal (operand.strides) -- then stridedElementOffset drops a
//     zero-stride axis exactly as the literal path does, so the kernel text
//     carries no multiply-by-zero. True when its strides are values of the
//     call. A lane with argumentStride and no runtimeStrides is treated as
//     all-true: NVRTC/PTX strides are run-time kernel values that the JIT
//     binding fingerprint does not fold (one artifact serves a broadcast
//     view and a materialized array of the same extents), and the
//     reference lane deliberately ignores operand.strides, so a baked zero
//     proves nothing for either.
// ---------------------------------------------------------------------------
template <typename Lane, typename = void>
struct HasArgumentStride : std::false_type {};
template <typename Lane>
struct HasArgumentStride<Lane, std::void_t<decltype(std::declval<Lane&>().argumentStride(
    std::declval<int>(), std::declval<int>()))>> : std::true_type {};

template <typename Lane, typename = void>
struct HasArgumentBase : std::false_type {};
template <typename Lane>
struct HasArgumentBase<Lane, std::void_t<decltype(std::declval<Lane&>().argumentBase(
    std::declval<int>()))>> : std::true_type {};

template <typename Lane, typename = void>
struct HasArgumentExtent : std::false_type {};
template <typename Lane>
struct HasArgumentExtent<Lane, std::void_t<
    decltype(std::declval<Lane&>().argumentExtent(std::declval<int>(), std::declval<int>())),
    decltype(std::declval<Lane&>().runtimeExtents(std::declval<int>()))>> : std::true_type {};

template <typename Lane, typename = void>
struct HasRuntimeStrides : std::false_type {};
template <typename Lane>
struct HasRuntimeStrides<Lane, std::void_t<decltype(std::declval<Lane&>().runtimeStrides(
    std::declval<int>()))>> : std::true_type {};

// ADR-0194: a kernel's SHAPE_TABLE records as the lane's own Index values, by
// flat kernel argument (inputs, then outputs), filled at the kernel's entry by
// readKernelShapeTable (RowDispatchTemplates.h). A lane declaring
// argumentExtent / runtimeExtents answers from it; it holds nothing for a
// kernel without a table, or for an argument the table has no record of (a
// runtime-state input).
template <typename Index>
struct KernelShapeTable {
  std::vector<uint8_t> present;
  std::vector<std::vector<Index>> extents, strides;
  // The argument words, by argument ordinal (RuntimeShapeTableLayout::argumentWord), and the span each member owns
  // (DispatchKernel::memberArguments). Every SCALAR_INTEGRAL word is read (member m's ordinal i at
  // arguments[memberArguments[m].integralScalars + i]); a size word a program reads through its own layout
  // (ScatterIndexTemplates.h) is left value-initialized here.
  std::vector<Index> arguments;
  std::vector<DispatchKernel::MemberArgumentWords> memberArguments;
  bool holds(int argument) const {
    return argument >= 0 && static_cast<size_t>(argument) < present.size() &&
           present[static_cast<size_t>(argument)] != 0;
  }
};

// ADR-0194 R2: the range member whose program is being emitted, the member whose words of the kernel's SHAPE_TABLE
// a lane reads (KernelShapeTable::memberArguments). The range emitter (emitAdmittedDispatchRangeStage) opens one
// RangeMemberScope around each member's emission; a nested scope restores the enclosing member on exit (a
// producer's epilogue emits the MAP members inside the producer's own emission). The slot holds kNoRangeMember
// while no scope is open, and activeRangeMember() then answers 0, a dispatch's one member. The
// AdmissionDeviceScope / ExprGatherSourcesScope pattern.
//
// Why a thread_local is a safe owner:
//  1. One emission runs on one thread, from emitDispatchRange / emitDispatchRangeStage to its return. Every lane
//     hook it calls is a synchronous call on that thread. A lane that compiles several sub-ranges in parallel
//     (Triton's compileSegment workers) runs each sub-range's whole emission on its own worker, and each worker
//     sees its own slot.
//  2. The scope is RAII. A throw out of a member's emission (throwUnadmitted, a lane defect) restores the
//     enclosing value while it unwinds.
//  3. Nothing reads the slot once emission returns. No async continuation, compile thread or replay reads it:
//     the emitted program holds argument-word ordinals, never the slot. So no value outlives the emission that
//     set it.
// The range witness (KernelPrimitiveLaneProbe.cpp RANGE_SCALAR) asserts the slot holds kNoRangeMember after
// every range admission, compile and run, a declined range included.
inline constexpr int kNoRangeMember = -1;
inline int& activeRangeMemberSlot() {
  static thread_local int member = kNoRangeMember;
  return member;
}
inline int activeRangeMember() {
  const int member = activeRangeMemberSlot();
  return member == kNoRangeMember ? 0 : member;
}

class RangeMemberScope {
 public:
  explicit RangeMemberScope(int member) : previous_(activeRangeMemberSlot()) { activeRangeMemberSlot() = member; }
  ~RangeMemberScope() { activeRangeMemberSlot() = previous_; }
  RangeMemberScope(const RangeMemberScope&) = delete;
  RangeMemberScope& operator=(const RangeMemberScope&) = delete;

 private:
  int previous_;
};

// ADR-0194 (ruling a6ef380a): a composite's row-call part reads its SCALAR_INTEGRAL words from the composite's own
// SHAPE_TABLE, at its RowDispatch::partArgumentBase inside the emitted member's span. emitMemberStage opens one
// PartArgumentScope around each part's emission. A nested scope adds its base to the enclosing one and restores it on
// exit: the RangeMemberScope pattern, and the same reasons a thread_local is a safe owner. Outside every part the
// base is 0.
inline size_t& activePartArgumentBaseSlot() {
  static thread_local size_t base = 0;
  return base;
}
inline size_t activePartArgumentBase() { return activePartArgumentBaseSlot(); }

class PartArgumentScope {
 public:
  explicit PartArgumentScope(size_t base) : previous_(activePartArgumentBaseSlot()) {
    activePartArgumentBaseSlot() = previous_ + base;
  }
  ~PartArgumentScope() { activePartArgumentBaseSlot() = previous_; }
  PartArgumentScope(const PartArgumentScope&) = delete;
  PartArgumentScope& operator=(const PartArgumentScope&) = delete;

 private:
  size_t previous_;
};

// The SHAPE_TABLE argument word of SCALAR_INTEGRAL slot `index` in the emitted member's span. It is the member's
// integral words, plus the emitted part's base inside them, plus the slot. Every lane that reads SCALAR_INTEGRAL
// computes the word here.
inline size_t integralScalarArgumentWord(const DispatchKernel::MemberArgumentWords& span, int32_t index) {
  return span.integralScalars + activePartArgumentBase() + static_cast<size_t>(index);
}

// The one coordinate -> element-offset computation (stridedElementOffset) and
// the per-axis bound check (coordinatesInside) that read these hooks are lane
// templates: RowDispatchTemplates.h.

// The dispatcher's IO adapter over section 5's lane interface (DispatchIO<Lane>) and the
// whole-space scratch table it reads (WholeSpaceScratchTable / WholeSpaceScratchScope) are lane
// templates: RowDispatchTemplates.h.


// ---------------------------------------------------------------------------
// 6. Registration: one call per backend.
// ---------------------------------------------------------------------------

// How a lane's table translates one primitive: its own statement, a
// composition of its other statements, or not at all. Lane-wide type
// declarations (ExprLaneTable::supplyType) are table data read the same way.
// SUPPLIED: the lane runs native's own kernel as a region of its graph.
enum class PrimitiveTranslation : uint8_t { TRANSLATED = 0, COMPOSED = 1, NOT_TRANSLATED = 2, SUPPLIED = 3 };

const char* primitiveTranslationName(PrimitiveTranslation translation);

// The type-erased form of one registered lane table. The accessor is the
// lane's own static table accessor (erased); it is called lazily, never at
// registration, so static-init order never forces a table seal.
using ErasedLaneAccessor = void (*)();
struct RegisteredLaneTables {
  std::string engine;  // one of the kEngineXxx constants (KernelExprEmitter.h)
  ErasedLaneAccessor accessor = nullptr;
  // admitDispatch on a default-constructed Lane over the registered tables,
  // decided with THIS entry's traits (`traits` below), not the borrowed
  // tables' own: a re-registration's override (LaneReRegistration.h, Metal's
  // fold order) reaches every trait admission reads. Called as
  // `entry.admit(entry, dispatch)`. ADR-0141 "Registered traits reach
  // admission".
  RouteVerdict (*admit)(const RegisteredLaneTables& entry, const RowDispatch& dispatch) = nullptr;
  // admitDispatchRange, the same way.
  RouteVerdict (*admitRange)(const RegisteredLaneTables& entry, const std::vector<RowDispatch>& members,
                             const std::vector<LongType>& segmentOutputs) = nullptr;
  PrimitiveTranslation (*exprPrimitive)(ErasedLaneAccessor accessor, ExprOp op) = nullptr;
  PrimitiveTranslation (*tensorPrimitive)(ErasedLaneAccessor accessor, TensorOp op) = nullptr;
  // Whether a plain matmul on the lane reaches its CONTRACT statement: the
  // statement is EMIT and takes the operand geometry such a matmul presents
  // on this lane (RowDispatchTemplates.h erasedMatmulContractEmitted). The
  // census's contraction order reads this, never the CONTRACT mode alone.
  bool (*matmulContractEmitted)(ErasedLaneAccessor accessor) = nullptr;
  // Whether the lane's emitted REDUCE is a library primitive folding in an
  // order of its own (TensorLaneTable::foldsInLibraryOrder). The census's
  // fold order (FoldUlpBounds.h laneFoldOrder) reads this.
  bool (*reduceFoldsInLibraryOrder)(ErasedLaneAccessor accessor) = nullptr;
  bool (*suppliesType)(ErasedLaneAccessor accessor, DataType type) = nullptr;
  // suppliedTokenOf over the registered tables: the supplied primitive an
  // admit / admitRange verdict names, or empty.
  std::string (*suppliedToken)(ErasedLaneAccessor accessor, const RouteVerdict& admission) = nullptr;
  // nativeSupplyOf over the registered tables: what `dispatch`'s native supply on this lane is (the lane-wide
  // supplied compute type, or the supplied primitive `admission` names), empty when none. The one supply source
  // nativeRegionAdmission is handed (admitMemberOnLane; admitDispatchRange reads nativeSupplyOf directly).
  std::string (*nativeSupply)(ErasedLaneAccessor accessor, const RowDispatch& dispatch,
                              const RouteVerdict& admission) = nullptr;
  LaneTableTraits (*traits)(ErasedLaneAccessor accessor) = nullptr;
  // The traits function of the lane whose tables these are, set once by
  // buildErasedLaneTableEntry and carried unchanged through a re-registration
  // (LaneReRegistration.h / a backend replacing `traits`). `traits != ownTraits`
  // is exactly "this engine overrides the borrowed tables' traits"; `admit`
  // above already decides with `traits`, so this is for introspection (the
  // catalog gate's override self-check derives an override from it).
  LaneTableTraits (*ownTraits)(ErasedLaneAccessor accessor) = nullptr;
  // Metadata selection only, not an emission receipt. Central erased wrapper,
  // never a per-op backend callback.
  bool (*resolveMapping)(ErasedLaneAccessor accessor, const RowDispatch& dispatch,
                         ResolvedProgramCall& call, std::string& rejection) = nullptr;
  // ADR-0141 (EmissionProbe.h): whether Lane implements probeEmission
  // (kernelspec::HasProbeEmission<Lane>::value), a pure compile-time fact set
  // once by registerLaneTables<Lane> at registration -- never derived from
  // whether probeRowEmission happened to run for this engine earlier in the
  // process. The catalog gate's probe-coverage check walks registeredLaneTables()
  // and reads this field directly, so its answer never depends on test order.
  bool hasProbeEmission = false;
  // LaneKernelStatus<Lane>::available (KernelLaneTables.h), a compile-time
  // fact set by registerLaneTables<Lane> like hasProbeEmission: whether the
  // lane claims the kernel status record. The catalog gate
  // (crossCheckKernelStatusCoverage) reports a DEVICE-memory engine without it.
  bool recordsKernelStatus = false;
  // Type-erased TensorLaneTable::coveredTypes(op) accessor: the operand/
  // accumulator types op's EMIT statement covers (e.g. the dtypes a CONTRACT
  // tile product takes, TensorLaneTable::covers). An empty return means the
  // table never declared covers(op, ...) for op (every type), which only
  // matters together with tensorPrimitive's mode -- a lane that EXPANDs or
  // REJECTs op never declares covers() for it either, so its empty list
  // means "not applicable", not "covers everything". Optional, like
  // hasProbeEmission above: not required by registerErasedLaneTables /
  // registerCheckableLaneTableEntry and not part of their conflicting-
  // registration check, so no existing direct RegisteredLaneTables
  // construction needs updating. Set by buildErasedLaneTableEntry for every
  // lane registered through registerLaneTables/registerCheckableLaneTables;
  // null only for an entry hand-built outside that helper.
  std::vector<DataType> (*tensorCoveredTypes)(ErasedLaneAccessor accessor, TensorOp op) = nullptr;
  // Type-erased ExprLaneTable::dtypeDomainOf / TensorLaneTable::dtypeDomainOf
  // accessors (primitive-dtype-domains.md step 1): `type`'s declared
  // DtypeDomainEntry for `op` on this lane's tables, a default-constructed
  // (UNDECLARED) entry when the lane never declared one. Optional, like
  // tensorCoveredTypes/hasProbeEmission above: not required by
  // registerErasedLaneTables / registerCheckableLaneTableEntry and not part
  // of their conflicting-registration check. Set by buildErasedLaneTableEntry
  // for every lane registered through registerLaneTables/
  // registerCheckableLaneTables; null only for an entry hand-built outside
  // that helper. Read by formatPrimitiveDeclarationReport's EXPR_DTYPE/
  // TENSOR_DTYPE lines (KernelPrimitiveConformance.cpp).
  DtypeDomainEntry (*exprDtypeDomain)(ErasedLaneAccessor accessor, ExprOp op, DataType type) = nullptr;
  DtypeDomainEntry (*tensorDtypeDomain)(ErasedLaneAccessor accessor, TensorOp op, DataType type) = nullptr;
  // Whether the entry's registered LaneTableTraits::indexRegionTypes is exactly the set of position-region
  // types the lane's own bindTypes binds from every ambient binding it accepts, on `device`
  // (RowDispatchTemplates.h erasedIndexRegionMismatch): empty when it is, otherwise why not. Called as
  // `entry.indexRegionMismatch(entry, device)` by the catalog gate (KernelSpecConsistency.cpp,
  // LANE_INDEX_REGION_DECLARATION). Optional, like tensorCoveredTypes above: set by buildErasedLaneTableEntry,
  // null only for an entry hand-built outside it.
  std::string (*indexRegionMismatch)(const RegisteredLaneTables& entry, const DeviceProfile& device) = nullptr;
  // The lane's vendor op list (DelegationVendorOpList.h): the outcome each sealed ExprOp / TensorOp table states,
  // the vendor op each mapped / emitted token names, and the lane's ProgramApiMapping rows, read from the tables
  // and the registration alone (RowDispatchTemplates.h erasedVendorOpList). formatDelegationVendorOpListReport
  // reads it for a lane of LaneKind::DELEGATION. Optional, like tensorCoveredTypes above: set by
  // buildErasedLaneTableEntry, null only for an entry hand-built outside it.
  LaneVendorOpList (*vendorOpList)(ErasedLaneAccessor accessor) = nullptr;
};

// The registered traits of the lane whose erased admission is running on this
// thread (a re-registration's override included), or null outside one. Bound
// by AdmissionLaneTraitsScope inside the erased admit wrappers, ONLY for the
// lane-internal admission callbacks (an ExprLaneTable node policy such as
// CPU-MLIR's or Triton's sum admission) that receive no KernelLane;
// everything that does receive the KernelLane reads the same traits from it
// (the registered-traits view the erased wrapper passes). ADR-0141
// "Registered traits reach admission".
const LaneTableTraits* activeAdmissionLaneTraits();

// Binds `traits` as this thread's active admission lane traits for the scope's
// lifetime, restoring the previous binding after. `traits` must outlive it.
class AdmissionLaneTraitsScope {
 public:
  explicit AdmissionLaneTraitsScope(const LaneTableTraits& traits);
  ~AdmissionLaneTraitsScope();
  AdmissionLaneTraitsScope(const AdmissionLaneTraitsScope&) = delete;
  AdmissionLaneTraitsScope& operator=(const AdmissionLaneTraitsScope&) = delete;

 private:
  const LaneTableTraits* previous_;
};

// Adds `entry` to the one registry (function-local static storage, so the
// registry itself can never be dropped by static-init order across TUs).
// Idempotent per engine name. Returns true so a TU can register from a
// namespace-scope `static const bool` initializer.
bool registerErasedLaneTables(const RegisteredLaneTables& entry);

// THE registration call, `registerLaneTables(kEngineVulkan, vulkanKernelLane)`
// from the backend's own TU, is a lane template (RowDispatchTemplates.h) that
// erases the lane into a RegisteredLaneTables and calls the function above.
// Replaces registerLaneCoverage / registerLaneEmitProbe /
// registerLaneProductionBoundary.

// Every registered lane table, in registration order.
std::vector<RegisteredLaneTables> registeredLaneTables();

// The registered tables of `engine`; false when none registered.
bool findLaneTables(const std::string& engine, RegisteredLaneTables& out);

// ---------------------------------------------------------------------------
// 6b. A SEPARATE, always-compiled registry: checkable-only lane tables.
// ---------------------------------------------------------------------------
//
// Some lanes (ACL, NNAPI, ...) have a real backend that only compiles on a
// specific host (an ARM Compute Library install, an Android NDK toolchain).
// Their real ExprLaneTable<Lane>/TensorLaneTable<Lane> construction, and the
// registerLaneTables() call above that makes an engine PLANNER-VISIBLE, stay
// entirely inside that backend's `#if HAVE_*` guard -- exactly as before.
// That leaves a gap: on every OTHER host, nothing about that table's SHAPE
// (every ExprOp/TensorOp assigned, seal()'s cycle check) ever compiles or
// runs, so a structural regression is invisible until a build that happens
// to have the real SDK hits it.
//
// A lane may ALSO register an SDK-free "metadata" projection of the exact
// same table shape (see graph/cpu/AclLaneMetadata.h / NnapiLaneMetadata.h
// for the pattern: a Lane type with no SDK-typed fields, statements that
// throw if ever invoked, built from the same ExprOp/TensorOp assignment the
// real lane uses) into THIS registry, unconditionally, on every host build.
//
// This registry is read ONLY by the catalog gate / consistency checks
// (KernelSpecConsistency.cpp's crossCheckProbeCoverage, and whatever else
// chooses to walk it) -- NEVER by GraphBackend admission, which reads
// findLaneTables()/registeredLaneTables() exclusively. Registering a lane
// HERE can therefore never make its engine selectable: admitOnRegisteredLane
// / canResolveSlot / planner dispatch do not know this registry exists.
// registerLaneTables() above and this registry are independent: the same
// engine name may appear in neither, one, or both (both, on a host where the
// real backend's SDK happens to be present too -- two different Lane types,
// no collision, since each registry is keyed and stored separately).
bool registerCheckableLaneTableEntry(const RegisteredLaneTables& entry);

// THE checkable-only registration call, registerCheckableLaneTables<Lane>
// (RowDispatchTemplates.h), mirrors registerLaneTables() exactly except for
// which registry it inserts into.

// Every checkable-only lane table, in registration order. Distinct from
// registeredLaneTables(); a caller that wants the union of both (e.g. to
// seal()-check every lane this host knows about, planner-visible or not)
// must call both and dedupe by `engine`.
std::vector<RegisteredLaneTables> checkableLaneTables();

// One admission answer a consumer still had to decide from its text (ADR-0168
// migration check): the producer or a layer between it and the consumer
// passes the fact as prose. `decided` says what the text decided --
// suppliedTokenOf records the native supply it recovered, the coverage census
// the cause token the wording named where the verdict's own fields name
// another. Deduplicated on (lane, decided, verdict cause); safe from any thread.
void recordRouteVerdictTextFallback(const char* lane, const std::string& decided, const RouteVerdict& admission);

// Every recorded fallback as "<lane>: <decided> [<cause>] <text>", sorted.
// Empty once every consumer reads the typed verdict alone.
std::vector<std::string> routeVerdictTextFallbacks();

// admitDispatch on `engine`'s registered tables: ADMIT iff that lane
// translates every primitive the dispatch's program reaches. A dispatch with
// no program answers its nativeReason; an unregistered engine answers so.
RouteVerdict admitOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch);

// The one native-region rule (ADR-0200 WU-0.3, ADR-0201 Decision 7.9), asked by every member admission -- the
// planner's per-slot ask (admitMemberOnLane) and each member of a range (admitDispatchRange) -- and by the census
// through admitMemberOnLane. `admission` is admitDispatch's answer for `dispatch`, `supplied` its native supply on
// the lane (nativeSupplyOf: the lane-wide supplied compute type or the supplied primitive the answer names), and
// `laneHasRegions` whether the lane registers a native-region mechanism (LaneTableTraits::nativeRegions). An admitted
// answer, a dispatch with no program, a lane without the mechanism and an unsupplied decline are returned unchanged.
// A supplied decline is admitted as one region of the segment -- a route planned before start, never a fallback after
// a throw -- on a device that computes on host memory, which runs the native op whatever capability the device's
// vendor lacks (K3); on any other device it is a DEVICE_LIMIT decline that keeps the supplied primitive.
// `nativeRegion`, when given, is set to whether the member was admitted as a region.
RouteVerdict nativeRegionAdmission(const RowDispatch& dispatch, const RouteVerdict& admission, const std::string& supplied,
                                   bool laneHasRegions, const char* laneName, bool* nativeRegion);

// admitDispatch on `entry`'s tables as a member of a backend segment, by nativeRegionAdmission. `supplied`, when
// given, receives the supplied primitive of a member admitted as a native region. The caller holding the NativeSlot
// still checks the region is buildable (nativeSlotRegionRejection).
RouteVerdict admitMemberOnLane(const RegisteredLaneTables& entry, const RowDispatch& dispatch,
                               bool* nativeRegion = nullptr, std::string* supplied = nullptr);

// admitMemberOnLane on `engine`'s registered tables; an unregistered engine answers so.
RouteVerdict admitMemberOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch,
                                         bool* nativeRegion = nullptr);

// Inspect the same production mapping selection without constructing IR.
// A true result is route metadata, NOT emitted/compiled/executed coverage.
bool resolveMappedCallOnRegisteredLane(const std::string& engine, const RowDispatch& dispatch,
                                       ResolvedProgramCall& call, std::string& rejection);

// admitDispatchRange on `engine`'s registered tables (one member: its
// admitOnRegisteredLane).
RouteVerdict admitRangeOnRegisteredLane(const std::string& engine, const std::vector<RowDispatch>& members,
                                        const std::vector<LongType>& segmentOutputs);

// Shared structural admission cache keyed by `(tablesKey, device, dispatch)` and
// versioned by `emissionOracleStamp()`, bridging per-slot admission (`erasedAdmit`)
// and per-member range admission (`admitDispatchRange`) inside the lowering ABI closure.
bool lookupAdmitDispatchCache(const void* tablesKey, const RowDispatch& dispatch, RouteVerdict* out,
                              std::string& keyBuf, uint64_t& stampOut, bool* cacheableOut);
void storeAdmitDispatchCache(const std::string& keyBuf, uint64_t stamp, const RouteVerdict& verdict);

// ADR-0141 (EmissionProbe.h): defined HERE, not in EmissionProbe.h,
// to break a real circular dependency -- EmissionProbe.h's probeRowEmission
// needs RowDispatch's full definition (a non-dependent parameter type, so
// its members must be visible at template-definition time, not deferred to
// instantiation), while RowDispatchTemplates.h's registerLaneTables<Lane>
// (which includes this file first) needs HasProbeEmission<Lane> to set
// RegisteredLaneTables::hasProbeEmission. Defining both exactly once, right
// here -- after KernelLane<Lane> (KernelLaneTables.h, included above) and
// RowDispatch itself (above in this file) are both already complete, and
// before RowDispatchTemplates.h needs them -- satisfies both sides
// with no duplicate definition. EmissionProbe.h includes this file first and
// simply uses these, never redefining them.
// `rejection` is a disagreement: the predicates admitted the row and the lane's
// real emission then failed, an EMISSION_DEFECT. `verdict` is the lane's typed
// answer when its emission reached a fact admission's tables cannot state, such
// as a vendor-library limit only a measurement on this build shows
// (RouteVerdict::libraryLimit). A non-ADMIT verdict is returned as-is, never
// reclassified as a defect; set at most one of the two.
struct ProbeResult {
  bool available = false;
  std::string rejection;
  RouteVerdict verdict;
};

template <typename Lane, typename = void>
struct HasProbeEmission : std::false_type {};
template <typename Lane>
struct HasProbeEmission<Lane, std::void_t<decltype(std::declval<Lane&>().probeEmission(
    std::declval<const KernelLane<Lane>&>(), std::declval<const RowDispatch&>()))>>
    : std::is_same<decltype(std::declval<Lane&>().probeEmission(
                       std::declval<const KernelLane<Lane>&>(), std::declval<const RowDispatch&>())),
                   ProbeResult> {};

}  // namespace kernelspec
}  // namespace sd

// The lane templates (RowDispatchTemplates.h, and through it FamilyStageDispatch.h and every family's
// stage hooks) are neither declared nor included here. This header is the dispatch vocabulary that
// planners, registries and reports read; a TU or lane header that instantiates a lane's admission,
// emission, addressing or registration, or reads a family hook's declarations, includes
// RowDispatchTemplates.h itself. Because the templates are declared only there, a TU that forgets it
// fails to compile instead of instantiating a template with no definition in sight; and an edit to a
// family hook recompiles the lane TUs alone, not every reader of the vocabulary.

#endif  // LIBND4J_KERNELSPEC_ROW_DISPATCH_H
