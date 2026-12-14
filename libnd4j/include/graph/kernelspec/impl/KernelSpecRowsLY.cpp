/* SPDX-License-Identifier: Apache-2.0 */
// ADR-0169 batch LY: layout / shape movement (permute, pad, roll, space_to_*,
// ...) -- existing LayoutExpansion kinds; aliases share a row.
// See KernelSpecBatchRows.h.
//
// order (generic/shape/order.cpp) is registered here. It is output->assign(input) into an output of the input's
// own shape and data type laid out 'f' (iArg 0 == 1) or 'c' (order.cpp:30-55): the forwarding copy the identity /
// stop_gradient rows state (KernelSpecOpTable.cpp forwardingRow), an IDENTITY row whose body is input 0, which
// RowDispatchSelect.cpp routes as one same-length CAST pair (describeCast) -- a per-element copy over each operand's
// own shape and strides, so the requested layout is the output's own. The sample asks for the 'f' layout, so a
// lane is compared on the relayout and not on a byte copy.
//
// Body-less rows (the KernelSpecRowsQT.cpp / KernelSpecRowsMO.cpp precedent). Every other op of this batch cannot
// yet be stated EXACTLY, and a row whose lanes compute something other than native is worse than no row, so each
// registers a row WITHOUT a body or program: every lane declines it with RouteCause::NO_PROGRAM and native runs it
// exactly as before. The row states the native contract the catalog checks -- identity, arity, a sample call native
// executes, admission through native DECLARE_TYPES (effectiveKernelSpecDtypes, so the hand mask narrows nothing) --
// and its notes name the primitive whose landing upgrades it to a program:
//   invert_permutation  no longer body-less: a RowGraph (below) folding the positions by the permutation's entries,
//                       behind a per-call value guard (native throws on a duplicate or out-of-range entry,
//                       invertPermutation.cpp).
//   dynamic_partition   no longer body-less: a RowGraph per partition count (below); each output's row count is that
//                       output's own leading extent, which native's shape function counted from the indices.
//   dynamic_stitch      (a) over variadic index operands, the output extent max(index) + 1 (DYNAMIC_OUTPUT_SIZE).
//   tear                (d) a TAD-split LayoutExpansion (one output per TAD along the iArg dimensions).
//   reverse_sequence    (b) a per-call guard on the sequence lengths and per-call iArg axes (seqDim, batchDim) in
//                       the body.
//   pad_input_bp, unpad_input, pad_input: the class B / C routes below.
// Every row is FUSED_LLM: kernelCategoryTrait(FUSED_LLM) is 0, so it states nothing the descriptor does not, and a
// DATA_MOVEMENT row without a movement program (IndexMovement / LayoutExpansion) would claim a movement it does not
// state.
//
// The three ops of generic/nn/unpad_input.cpp (unpad_input, pad_input, pad_input_bp; paths
// below are under libnd4j/include/ops/declarable/) were read against their native
// bodies and against what a row-addressed data movement reaches: IndexMovement.h
// (the INDIRECT gather / scatter conventions, among them legacy_pull_rows'
// clamped gather), KernelSpec::CompactionKind with CoordinateCompactionContract.h,
// and DynamicOutputExtents.h. None of the three can be stated EXACTLY with what
// exists today, and a row whose lanes compute a different equation than native is
// worse than no row: KernelSpecLaneRowParityTest builds its native baseline from
// the row's own samples and would fail on the first admitted call, or a production
// plan would run a lane that disagrees with native. Each therefore carries a body-less
// row (above); there is no class D (every op below moves data). The route of each op, a
// composition over primitives (ADR-0184 decision 3), is recorded here so its program
// can be written the day the primitives it names land. A missing capability is
// never answered with a new op-shaped kind such as a CompactionKind.
//
// The value-dependent output extent, answered once for all three:
//   * DynamicOutputExtents.h:22-25 and CoordinateCompactionContract.h:29-35 serve
//     OP_TRAIT_DYNAMIC_OUTPUT_SIZE slots -- where / where_np's coordinate forms,
//     unique, unique_with_counts, listdiff -- with a GROW before and a SHRINK after
//     the launch. KernelSpec::CompactionKind (KernelSpec.h:1650) is exactly NONE,
//     WHERE_COORDINATES, WHERE_NP, UNIQUE, UNIQUE_COUNTS, LIST_DIFF, IN_TOP_K.
//   * unpad_input is not such a slot. Its descriptor states DATA_DEPENDENT, not
//     DYNAMIC_OUTPUT_SIZE (:234), and its shape function returns the static worst
//     case [B * S, H] ("total_tokens is data-dependent; use an upper-bound shape",
//     :210-216): the kept count appears only in cu_seqlens[B] and as a zero tail.
//     The GROW/SHRINK machinery does not apply, and no CompactionKind packs the rows
//     a mask keeps.
//   * pad_input's extent depends on values the other way: its shape function reads
//     two scalar VALUES (inputs 2 and 3, :367-381; setShapeValueInputs({2, 3}),
//     :392), the VALUE_DEPENDENT_SHAPE trait (:384). The output is exactly
//     [batch_size, max_seq_len, H], so no dynamic extent is involved either.
//
// Class B -- a RowGraph of existing rows or one named building block is missing:
//   pad_input_bp (:395-512; its guard is NOT_EXCLUDED(OP_pad_input), :258-513)
//     Native. grad_padded [B, S, H] (rank 3, :412) and indices [T] INT64 (rank 1,
//     :414, :423) -> grad_unpadded [T, H] (shape fn :488-502): row i is the (b, s)
//     row of grad_padded with b * S + s = clamp(indices[i], 0, B * S - 1)
//     (:465-469), copied bit for bit through the operands' own strides (:448-478).
//     The clamp needs B * S > 0 when T > 0 (:433-436); T == 0 or H == 0 returns
//     early (:436). Traits DATA_MOVEMENT | FULLY_WRITING | BACKWARD (:506). It is
//     the adjoint of pad_input's scatter, which clamps by the same rule (:292-294).
//     What exists. A clamped GATHER row: legacy_pull_rows (IndexMovement{GATHER,
//     REPLACE, indexOperand 1, dataOperand 0, clampOutOfRange, ...},
//     KernelSpecOpTable.cpp:1953-1964; IndexMovement::clampOutOfRange,
//     IndexMovement.h:145-151).
//     What is missing. A gather that reads the data operand's leading axes as ONE
//     flattened axis (b = r / S, s = r % S). `axis` addresses one axis
//     (IndexMovement.h:119-123) and the clamped family reads a rank-1 or rank-2
//     table only (tadDimensionIArg, :152-155), so none states a rank-3 [B, S, H]
//     source indexed by b * S + s.
//     Route (ADR-0184 decision 3). A RowGraph of existing rows, so no new gather
//     mode: reshape to the [ArgBinding::leadingProductOfInput(0),
//     ArgBinding::trailingDimOfInput(0)] view, then legacy_pull_rows. (A gather
//     convention over flattened leading axes would be an argument convention on
//     IndexMovement, acceptable while no op name keys it.) A RowGraph is DATA in
//     impl/RowGraph.cpp that must be listed in declaredRowGraphs() so the reference
//     harness proves it against native; a batch file cannot declare one.
//     dtypes: ALL_FLOATS for input 0 and output 0, INT64 for input 1 (:508-510); the
//     copy is dtype-blind, and the row's mask follows the descriptor.
//     Samples: grad_padded [2, 3, 4]; indices a literal INT64 [4] {0, 2, 3, 5} ->
//     [4, 4]; a clamping case {-1, 6} (rows 0 and 5).
//
// Class C -- a composition over scan, store and reduce primitives; no new contract
// (ADR-0184 decision 3):
//   unpad_input (:40-243; its guard is NOT_EXCLUDED(OP_unpad_input))
//     Native. hidden_states [B, S, H], any float, rank 3 (:64); attention_mask
//     [B, S], BOOL / INT32 / INT64 (:237), rank 2 (:66); a nonzero entry keeps its
//     row. Four outputs (CUSTOM_OP_IMPL(unpad_input, 2, 4, false, 0, 0), :55; shape
//     fn :201-231): unpadded [B * S, H] (the kept rows in (b, s) order, then a zero
//     tail), indices [B * S] INT64 (the flat b * S + s of each kept row, then
//     zeros), cu_seqlens [B + 1] INT64 (the running count of kept rows, from 0) and
//     max_seqlen [1] INT64 (the largest per-batch count). Every output element is
//     written (OP_TRAIT_FULLY_WRITING, :97-98).
//     Why there is no program. This is a stable row compaction by a mask that also emits
//     three outputs derived from the same scan, with static worst-case extents and a
//     zero tail. IndexMovement states one gather or scatter, and CompactionKind
//     (above) states compactions whose extents the GROW/SHRINK pass resizes; none
//     states a packed-rows + flat-index + prefix-count + max quadruple.
//     Route (ADR-0184 decision 3). A scan, a store at a computed index and a max
//     reduce, the four results being one multi-result node: the per-batch kept
//     counts and max_seqlen are REDUCEs, cu_seqlens and the destination row of
//     every kept row are a CUMSUM scan, and the packed rows and flat source indices
//     are stores at that computed destination into the static worst-case extent,
//     which is FILLed with zero first so the tail is native's zero tail. No new
//     CompactionKind (mask row-pack) in KernelSpec.h, no decode in
//     CoordinateCompactionContract.cpp and no static-extent mode there: the
//     GROW/SHRINK pass never applies to this op.
//     dtypes: hidden ALL_FLOATS, mask {BOOL, INT32, INT64}; outputs ALL_FLOATS and
//     three INT64 (:236-241).
//     Samples: hidden [2, 3, 4]; mask a literal INT32 [2, 3] {1, 1, 0, 1, 0, 1} at
//     operand 1 (4 kept rows: indices {0, 1, 3, 5}, cu_seqlens {0, 2, 4},
//     max_seqlen 2).
//
//   pad_input (:258-392)
//     Native. unpadded [T, H] (rank 2, :267), indices [T] INT64 (rank 1, :269,
//     :281-285) and two INT64 scalars batch_size B and max_seq_len S read BY VALUE
//     (:262-263, :274-275; both >= 0, :278) -> padded [B, S, H] (shape fn
//     :367-381). The output is zero-filled (:326-337), then row t is copied to flat
//     row clamp(indices[t], 0, B * S - 1) of the [B * S, H] view (:339-361). The
//     clamp needs B * S > 0 when T > 0 (:296-298); duplicate indices write one row
//     "with no ordering guarantee" (:339-341); an empty output returns early (:299).
//     Traits DATA_MOVEMENT | FULLY_WRITING | VALUE_DEPENDENT_SHAPE (:384).
//     Why there is no program. IndexMovement's SCATTER builds a zero output shaped by a
//     shape-VECTOR operand (IndexMovement.h:111-116, scatter_nd); here the leading
//     extents come from two scalar values and the last from input 0. clampOutOfRange
//     is "GATHER only" (IndexMovement.h:145-146), and a SCATTER row takes the
//     per-invocation checkIndices reject gate instead (IndexMovement.h:133-135). The
//     index is a flat row of the merged [B, S] axes (div/mod by S), which neither
//     `axis` nor `indexDepth` (IndexMovement.h:119-130) states.
//     Route (ADR-0184 decision 3). A SCATTER convention over flattened leading axes
//     with clamped ids and a zero base shaped by scalar operand values: an argument
//     convention on IndexMovement, acceptable while no op name keys it, sharing the
//     flattened-axis addressing of pad_input_bp's route, decoded in
//     IndexMovement.cpp and read by the lane index-write templates. The duplicate-id
//     order must be stated by the row, since native promises none.
//     dtypes: unpadded ALL_FLOATS; indices, batch_size and max_seq_len INT64; output
//     ALL_FLOATS (:386-390).
//     Samples: unpadded [4, 4]; indices a literal INT64 [4] {0, 2, 3, 5}; batch_size a
//     literal INT64 {2} and max_seq_len a literal INT64 {3} -> padded [2, 3, 4].
//
// Native doc drift (not edited here): unpad_input.cpp:46 documents the mask as
// "INT32 or BOOL" while DECLARE_TYPES admits INT64 as well (:237).

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/impl/KernelSpecBatchRows.h>
#include <graph/kernelspec/impl/KernelSpecBuiltinRegistration.h>
#include <system/op_boilerplate.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

bool registerLYRows(std::string* err) {
  bool ok = true;
  std::string rowErr;
  auto require = [&](bool registered) {
    if (registered) return;
    ok = false;
    if (err != nullptr) *err += (err->empty() ? "" : "; ") + rowErr;
    rowErr.clear();
  };
  (void)require;
#if NOT_EXCLUDED(OP_order)
  // order.cpp:30-37: output->assign(input); :47-55: the output is the input's shape and data type in 'f' order when
  // iArg 0 == 1, else 'c' (CUSTOM_OP_IMPL(order, 1, 1, false, 0, 1): the iArg is required).
  require(KernelSpecBuilder("order")
              .category(KernelCategory::IDENTITY)
              .inputs(1)
              .dtypes(KDT_COMMON_TYPES)
              .signature(builtinNativeFloatSignature(1))
              .signature(builtinIntegerSignature(1))
              .signature(builtinDescribedBoolSignature(1, "order on bool storage"))
              .iArgDefault("isFOrder", 0, 1)
              .sampleInputShapes(std::vector<std::vector<int64_t>>{{2, 3}})
              .notes("order: the input copied element for element into an output of its own shape and type laid out "
                     "'f' (iArg 0 == 1) or 'c'")
              .body([](ExprGraph& g) { return g.input(0); })
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_invert_permutation)
  // invert_permutation (transforms/invertPermutation.cpp:33-47): a vector permutation of [0, N), ANY same mode;
  // output[input[i]] = i. Sample the permutation {1, 0}: the sample is cast to every swept type, and BOOL holds
  // only the entries 0 and 1, so a longer permutation is {1, 0, 1, 1} there, which native and the guard both
  // refuse as duplicates. Longer permutations run through Permute's gradient (SecondOrderGradientTestSweep).
  // Composite: kInvertPermutationGraph (RowGraph.cpp buildInvertPermutationGraph), the positions folded by the
  // permutation's own entries; the per-call permutation guard is checkInvertPermutationOnHost
  // (IndexMovementSlot.cpp).
  {
    extern const RowGraph kInvertPermutationGraph;
    require(KernelSpecBuilder("invert_permutation")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(1)
                .sampleInputShapes({{2}})
                .sampleInputValues({{1.0, 0.0}})
                .notes("composite RowGraph: output[input[i]] = i as the positions 0..N-1 keyed-folded by the input's "
                       "entries into N classes, behind a per-call permutation guard on a host-current input")
                .composite(&kInvertPermutationGraph)
                .registerSpec(&rowErr));
  }
#endif

  // Body-less rows (see the note at the top): no program, so native runs each.

#if NOT_EXCLUDED(OP_dynamic_partition)
  // dynamic_partition (transforms/dynamic_parititon.cpp:34-118): data ANY and partition ids of the data's leading
  // shape; iArg 0 numPartitions required; output e holds the data slices whose id is e, in order (an id outside
  // [0, numPartitions) belongs to none); numeric, BOOL, FP8 and string outputs. Sample [4, 3] over ids {0, 2, 0, 1}
  // -> [2, 3], [1, 3], [1, 3]. One RowGraph per partition count up to 4 (RowGraph.cpp buildDynamicPartitionGraph): per
  // partition, a stable partition of the slice ordinals (its members first, a scatter_add at each slice's own
  // destination) and a gather of the first n_p of them, n_p being that output's leading extent.
  {
    extern const RowGraph kDynamicPartition3Graph;
    extern const RowGraph kDynamicPartition1Graph;
    extern const RowGraph kDynamicPartition2Graph;
    extern const RowGraph kDynamicPartition4Graph;
    require(KernelSpecBuilder("dynamic_partition")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_ALL_TYPES)
                .inputs(2)
                .iArgDefault("numPartitions", 0, 3)
                .sampleInputShapes({{4, 3}})
                .literalIntInput(1, {0, 2, 0, 1}, DataType::INT32, {4})
                .notes("composite RowGraph per partition count <= 4: a stable split of the data slices by partition id, "
                       "each output's row count that output's own leading extent (a string, FP8 or converting call, "
                       "non-integer ids and more than 4 partitions decline)")
                .composite(&kDynamicPartition3Graph)
                .compositeAlternatives({&kDynamicPartition1Graph, &kDynamicPartition2Graph, &kDynamicPartition4Graph})
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_dynamic_stitch)
  // dynamic_stitch (transforms/dynamic_stitch.cpp:32-128): K integer index inputs, then K data inputs each shaped
  // like its indices followed by a row's dimensions; output [max(index) + 1, row...] with output[index[k][j]] =
  // data[k][j]. Sample two partitions, indices {0, 2} and {1, 3}, data [2, 3] each -> [4, 3].
  require(KernelSpecBuilder("dynamic_stitch")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_ALL_TYPES)
              .inputs(4)
              .sampleInputShapes({{2}, {2}, {2, 3}, {2, 3}})
              .literalIntInput(0, {0, 2}, DataType::INT32, {2})
              .literalIntInput(1, {1, 3}, DataType::INT32, {2})
              .notes("body-less: output[index[k][j]] = data[k][j] over variadic index / data lists, extent "
                     "max(index) + 1 (DYNAMIC_OUTPUT_SIZE); needs (a) a computed-index scatter over variadic index "
                     "operands")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_tear)
  // tear (transforms/tear.cpp:32-78): ANY same mode; iArgs the TAD dimensions (at least one, each in [0, rank));
  // one output per TAD. Sample [3, 4] torn along dimension 1 -> three [4] outputs.
  require(KernelSpecBuilder("tear")
              .category(KernelCategory::FUSED_LLM)
              .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
              .dtypes(KDT_COMMON_TYPES)
              .inputs(1)
              .iArgDefault("dimension", 0, 1)
              .sampleInputShapes({{3, 4}})
              .notes("body-less: one output per TAD along the iArg dimensions; needs (d) a TAD-split "
                     "LayoutExpansion")
              .registerSpec(&rowErr));
#endif

#if NOT_EXCLUDED(OP_reverse_sequence)
  // reverse_sequence (transforms/reverseSequence.cpp:35-130): input rank > 1 (numeric, BOOL or string); seqLengths
  // a CONTROL vector of INT32 / INT64 with one entry per batch, each in [0, extent(seqDim)]; iArg 0 seqDim required,
  // iArg 1 batchDim (default 0); in batch b the first seqLengths[b] positions along seqDim are reversed. Sample
  // [2, 4], batch axis 0, sequence axis 1, lengths {3, 1}.
  {
    extern const RowGraph kReverseSequenceRank2Batch0Seq1Graph;
    extern const RowGraph kReverseSequenceRank2Batch1Seq0Graph;
    extern const RowGraph kReverseSequenceRank3Batch0Seq1Graph;
    extern const RowGraph kReverseSequenceRank3Batch1Seq0Graph;
    require(KernelSpecBuilder("reverse_sequence")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_COMMON_TYPES)
                .inputs(2)
                .iArgDefault("seqDim", 0, 1)
                .iArgDefault("batchDim", 1, 0)
                .sampleInputShapes({{2, 4}})
                .literalIntInput(1, {3, 1}, DataType::INT32, {2})
                .composite(&kReverseSequenceRank2Batch0Seq1Graph)
                .compositeAlternatives({&kReverseSequenceRank2Batch1Seq0Graph, &kReverseSequenceRank3Batch0Seq1Graph,
                                       &kReverseSequenceRank3Batch1Seq0Graph})
                .notes("reverse_sequence: fixed-(rank, batchDim, seqDim) RowGraphs for rank 2/3 batch-first and "
                       "time-major layouts over KDT_COMMON_TYPES (other ranks/axes/strings decline to native; assumes "
                       "valid 0 <= seqLengths[b] <= sizeAt(seqDim))")
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_unpad_input)
  // unpad_input: stream-compacted hidden rows, flat indices, cu_seqlens, and max_seqlen.
  // Sample hidden [2, 3, 4] and the literal INT32 mask {1, 1, 0, 1, 0, 1}.
  {
    extern const RowGraph kUnpadInputGraph;
    require(KernelSpecBuilder("unpad_input")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(2)
                .sampleInputShapes({{2, 3, 4}})
                .literalIntInput(1, {1, 1, 0, 1, 0, 1}, DataType::INT32, {2, 3})
                .notes("composite RowGraph: stable cumsum/scatter_add compaction for unpadded rows, flat indices, "
                       "cu_seqlens, and max_seqlen")
                .composite(&kUnpadInputGraph)
                .registerSpec(&rowErr));
  }
#endif

#if NOT_EXCLUDED(OP_pad_input)
  // pad_input: zero base [B, S, H] with unpadded rows scattered to clamped flat indices.
  {
    extern const RowGraph kPadInputGraph;
    require(KernelSpecBuilder("pad_input")
                .category(KernelCategory::FUSED_LLM)
                .traits(kernelCategoryTrait(KernelCategory::FUSED_LLM))
                .dtypes(KDT_FLOAT_TYPES)
                .inputs(4)
                .sampleInputShapes({{4, 4}})
                .literalIntInput(1, {0, 2, 3, 5}, DataType::INT64, {4})
                .literalIntInput(2, {2}, DataType::INT64)
                .literalIntInput(3, {3}, DataType::INT64)
                .notes("composite RowGraph: clamped flat-row scatter_upd into zero-tiled [B*S, H] reshaped to [B, S, H]")
                .composite(&kPadInputGraph)
                .registerSpec(&rowErr));
  }
  // pad_input_bp is registered as a real RowGraph composite (reshape + legacy_pull_rows) in KernelSpecRowsLB.cpp.
#endif
  return ok;
}

}  // namespace kernelspec
}  // namespace sd
