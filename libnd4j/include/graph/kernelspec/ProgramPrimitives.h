/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PROGRAM_PRIMITIVES_H
#define LIBND4J_KERNELSPEC_PROGRAM_PRIMITIVES_H

// Which tensor primitives (TensorOp tokens) a row program kind needs from a backend lane, DECLARED as
// one data table per (RowProgramKind, presentation) instead of being scattered across the
// requireTokens(...) / legality(...) calls of the *Templates.h admission code.
//
// STAGE 0 (this header): data + a pure function over a built dispatch + a conformance check. No
// template reads this table yet and nothing it says changes an admission decision. The table is a
// TRANSCRIPTION of the admission checks it cites (ProgramPrimitiveEntry::source and the comments in
// impl/ProgramPrimitives.cpp name file:line for every token); it is never derived from what a probe
// observed. A (kind, presentation) whose admission was not read end to end is `declared == false`
// with a reason; an incomplete declaration is worse than an undeclared one.
//
// Presentation: whether the lane presents whole tensors (WHOLE) or one position at a time (POSITION).
// Named ProgramLanePresentation because kernelspec already owns a struct ProgramPresentation
// (KernelTemplates.h:608, the per-stage tile/lane presentation of ADR 0162): a different concept.
// The structural expansion of READ / OFFSET / BELOW (TensorLaneTable::structuralPrimitives) is NOT
// restated per kind: an entry lists READ / OFFSET / BELOW itself and the lane's own expansion rule
// applies on top of it.
//
// Conditions are a CLOSED, named list. ROW / DTYPE / SHAPE conditions are decided from the
// lane-independent RowDispatch alone (programConditionsOf); LANE conditions are things the lane
// itself declares in its table (the probe's REDUCE / CONTRACT path axes) and are supplied by the
// caller of programTokens: a fact of the lane's token modes (REDUCE_EXPANDED) as a plain list, a
// fact decided per call (CONTRACT_EXPANDED_FOR_CALL) through a ProgramLaneConditionProvider.
//
// The types named below are the existing ones, each taken from the header that defines it: ExprOp from
// KernelExpr.h, TensorOp from KernelLaneTables.h, ReduceMonoid from ReduceContract.h, and RowProgramKind
// and RowDispatch from RowDispatch.h. A caller includes this header alone.

#include <graph/kernelspec/KernelExpr.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/ReduceContract.h>
#include <graph/kernelspec/RowDispatch.h>
// After RowDispatch.h, whose family hooks include it in context (ProgramAdmission.h must not be first).
#include <graph/kernelspec/ProgramAdmission.h>

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// A lane that presents whole tensors versus one position at a time.
enum class ProgramLanePresentation : uint8_t { WHOLE = 0, POSITION };
inline constexpr int kProgramLanePresentationCount = 2;

// Where a condition is decided.
//   ROW   a field of the row's own contract/program in the dispatch
//   DTYPE a type binding the dispatch fixed (compute vs storage)
//   SHAPE an extent/count the dispatch fixed
//   LANE  a fact of the lane: a mode its own table declares, a capability its type has, its fold order, or what
//         it answers for one call (supplied by the caller, never read from a dispatch)
enum class ProgramConditionSource : uint8_t { ROW = 0, DTYPE, SHAPE, LANE };

// The closed list of named conditions. Order is the canonical (sorted) order of every printed list.
enum class ProgramCondition : uint8_t {
  // ROW
  CAST_NARROWS = 0,                         // some cast pair's step is NARROW
  FILL_VALUE_FROM_TENSOR,                   // SCALAR_FILL whose value is a tensor operand
  FILL_VALUE_FROM_CONSTANT,                 // FILL / SCALAR_FILL whose value is a constant or argument
  POSITION_READS_CONTROLS_OR_FILL_OPERAND,  // some position output reads an operand, a control, or fills from an operand
  POSITION_SELECTS_OWNED_READ,              // some movement output reads under an ownership predicate
  POSITION_FILLS,                           // some position output has a fill
  POSITION_BODY_WITHOUT_MOVEMENT,           // some creation output computes a body
  REDUCE_FOLDS,                             // some output is a real fold (not a wired-empty-axes identity)
  REDUCE_INDEX_MONOID,                      // some folding output has a pass whose monoid is an index monoid (ARGMAX / ARGMIN, built by indexProgram)
  REDUCE_POSITION_CARRIER,                  // some folding output has a non-index pass that folds an INT64 position carrier (needsReducePosition)
  SCATTER_INDEX_BASE_OPERAND,               // the scatter updates a base operand
  SCATTER_INDEX_FRESH_OUTPUT,               // the scatter builds a fresh output
  SCATTER_INDEX_HAS_ROWS,                   // at least one index row
  SCATTER_INDEX_FOLDS_VALUES,               // index rows and a non-REPLACE op or an accumulating monoid
  SCATTER_INDEX_ACCUMULATES,                // index rows and an ADD / SUB monoid
  SCATTER_UPDATE_FOLDS,                     // the tad fold folds entries
  SCATTER_UPDATE_CONVERTS,                  // the tad fold folds entries with an opcode that converts
  ORDER_STAGE_READS_OPERANDS,               // not the always-false in_top_k membership stage alone
  TOKEN_READS_MASK_OR_HISTORY,              // the token program has a mask or a history input
  MAP_INDEX_READ_ALL_ZERO,                  // an index read whose result is the zero FILL (plan.indexRead.allZero)
  MAP_INDEX_READ_ADDRESSED,                 // an index read that addresses a table (plan.indexRead.present, not allZero)
  MAP_INDEX_READ_ID_STREAM,                 // an addressed index read whose ids come from a stream (indexRead.idStream >= 0)
  MAP_INDEX_READ_SELECTS,                   // an addressed index read that selects: several table streams or no clamp
  MAP_INDEX_READ_UNCLAMPED,                 // an addressed index read that does not clamp out-of-range ids
  MAP_BODY_PROGRAM,                         // a MAP that is not an index read: it runs a body over its inputs
  MAP_POSITIONS_STAGE,                      // a body MAP with a positions stage: no output, or some output is not a fold
  MAP_BOUND_INPUT,                          // a body MAP with an input that is a bound tArg constant
  MAP_NARROWS_STORAGE,                      // a body MAP that narrows: an input read via the output, or a non-boolean output
  MAP_SUMS_OUTPUT,                          // a body MAP with a summed output (a whole lane RESHAPEs it)
  MAP_FOLDS_OUTPUT,                         // a body MAP with an output summed over at least one axis (kernelExprMapFolds)
  NORM_PARAM_REALIGNED,                     // some parameter operand is RESHAPEd to its aligned shape (normParamRealignment)
  NORM_PARAM_GRADIENTS,                     // the normalization program stores parameter gradients
  LOSS_PASSES,                              // the loss reduction program folds at least one pass
  LOSS_SUMS_TO_WEIGHTS_SHAPE,               // some loss output sums down to the weights shape (dLdw under BROADCAST weights)
  MATMUL_STAGED,                            // d.matmulParts is non-empty: the dispatch runs its parts and combines and never a contraction stage of its own (RowDispatchStages.cpp:299-495); programTokens answers it as the union of its parts
  MATMUL_STAGED_SCRATCH,                    // a staged program with plan-owned scratch (a combine or a declared scratch slot): a whole-space lane must register RESHAPE (RowDispatchStages.cpp:361-368)
  MATMUL_OWN_CONTRACTION,                   // the dispatch runs its own contraction stage: no parts, and an addressing the contraction supports (RowDispatchTemplates.h:1717-1718). The positive complement of MATMUL_STAGED: a `when` is a conjunction with no negation, so "not staged" has no other spelling
  MATMUL_WHOLE_VIEW_INDIRECT,               // some whole-presented operand view, or the output view, is not a direct reshape (RowDispatchTemplates.h:574-591)
  MATMUL_PASSES,                            // an own contraction whose program folds passes (d.matmulProgram.passes, RowDispatchTemplates.h:1720)
  RECURRENT_SCAN_ACTUAL_LEN,                // the recurrent scan reads a per-batch actual length (recurrentScanOperands: hasActualLen and an input in range), so the lane SELECTs (CarriedStageHooks.h admitFamilyStage RECURRENT_SCAN)
  RECURRENT_SCAN_PREFIX,                    // the recurrent scan writes the per-step prefix output (recurrentScanOperands: hasPrefix and an output in range), so a streamed lane WHENs and a whole-space lane's tensorized region SELECTs the checkpoint slice (CarriedStageHooks.h admitFamilyStage RECURRENT_SCAN)
  RECURRENT_SCAN_COMMIT,                    // gated_delta_rule's in-place commit form (recurrentScanOperands: hasCommitFlag and the flag an input in range): a streamed lane WHENs the stateIn store and needs LANE_INPUT_WRITE; a whole-space lane SELECTs the whole stateIn (stateIn <- select(flag, F, L)), needs LANE_INPUT_WRITE and declines unless LANE_WRITTEN_INPUTS_FIRST lifts it (CarriedStageHooks.h carried::recurrentScanCommitReason)
  EINSUM_REDUCTION_STAGE_FOLDS,             // some einsum stage has one operand and folds contracted labels: it loops and fills a running sum (CarriedStageHooks.h:677-681)
  EINSUM_CONTRACTION_STAGE,                 // some einsum stage is a contraction (an operand count other than one): admitStreamedContract (CarriedStageHooks.h:683-690)
  DENSE_RECURRENCE_SEQ_LEN_MASK,            // the dense recurrence reads a per-batch sequence length (lstmLayer / gru seqLen, Elman rnn maxTimeStep: denseRecurrenceGeometryOf's seqLenMask operand, a kernel input), so a whole-space lane's tensorized region freezes, zeroes and (a backward walk) re-addresses by SELECT (CarriedStageHooks.h admitFamilyStage DENSE_RECURRENCE)
  DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64,   // the runtime-loop state ring has a non-positive slot count, an element count beyond INT64 or a byte size beyond INT64: a streamed lane declines (CarriedStageHooks.cpp:368-375)
  COMPACTION_MEMBERSHIP_ALWAYS_FALSE,       // an in_top_k program whose membership is always false (no class, or k <= 0): topKMembership.alwaysFalse (IndexedWriteStageHooks.cpp:210)
  COMPACTION_MEMBERSHIP_LIVE,               // an in_top_k program whose membership is live: the stage reads its operands (IndexedWriteStageHooks.cpp:211)
  COMPACTION_SELECTS,                       // the selection form (a row mask or a broadcast selection): one SELECT stage, no scratch (IndexedWriteStageHooks.cpp:213-214, CompactionTemplates.h:474-477)
  COMPACTION_SCANS,                         // a scan form (count-only, replacement or gather): FLAGS, SCAN_SEED, SCAN_STEP stages over stage scratch (IndexedWriteStageHooks.cpp:215-229, CompactionTemplates.h:478-497)
  COMPACTION_GATHERS,                       // the gather form: a binary-search GATHER stage (IndexedWriteStageHooks.cpp:226-227)
  COMPACTION_COMPARES_KEYS,                 // a scan form whose kind compares keys across positions: unique, unique_with_counts or listdiff (IndexedWriteStageHooks.cpp:217-218)
  COMPACTION_PER_POSITION_ONLY,             // a program that runs per-position stages over stage scratch with LOOP: every form but the selection form and the coordinate gather (MEMBERSHIP, COUNT, REPLACE, the key GATHER of unique, unique_with_counts, listdiff). A whole-space lane's stage plan declines it before any token (familyStages of COMPACTION, kWholeSpaceStages)
  COMPACTION_COORDINATE_GATHER,             // the coordinate gather (form GATHER, kind WHERE_COORDINATES or WHERE_NP): on a whole-space lane one whole-operand stage that asks no TensorOp (familyStages of COMPACTION, wholeSpaceCoordinateStage, admitFamilyStage)
  COMPACTION_SELECT_ROW_MASK,               // a selection-form program whose condition is a dim-0 row mask (c.rowSelection): the whole-operand selection RESHAPEs it (wholeOperandSelectionTokens)
  COMPACTION_NMS,                           // a greedy non_max_suppression program (V2/V3/OVERLAPS): one carried stage over work/count scratch using LOOP/WIDEN/NARROW/BROADCAST/FILL and LANE_INDEX_BRIDGE
  UPDATER_TENSOR_HYPERPARAMETERS,           // the updater's hyperparameters are scalar tensor inputs (inputs > operands), not plan constants (UpdaterStageHooks.h:45)
  UPDATER_FILLS,                            // the updater program materializes a constant (every plan-constant update; a tensor update except sgd) (UpdaterStageHooks.h:94)
  UPDATER_SELECTS,                          // the updater program picks between values (ada_max / ams_grad maximum; a tensor update's epsilon guard) (UpdaterStageHooks.h:141, 152)
  RANDOM_DRAWS,                             // a RANDOM_GENERATION program that draws (randomFamilyPlanOf: plan.draws), so it loads the four generator-state words: Walk::loadState asks TAKE, WIDEN, BROADCAST and FILL (RandomStageHooks.h; a schedule's plan.draws is ScheduleFacts::draws, so a zero-trial BINOMIAL, whose REPEAT never runs a round, has none)
  RANDOM_READS_OPERAND,                     // a RANDOM_GENERATION program that loads an operand element: Walk::load asks TAKE (a MAP tensor input, an integer-uniform bound that names a tensor, dropout's x, the bias sum's operands, a reachable schedule LOAD)
  RANDOM_SELECTS,                           // a RANDOM_GENERATION schedule whose walk asks SELECT: a LESS, a SELECT, an EXPRESSION with a boolean output (predicateOf), or a REPEAT that is walked (repeat selects per carried value)
  RANDOM_LOOPS,                             // a RANDOM_GENERATION schedule with a REPEAT that is walked (limit > first and a carried input): Walk::loop asks LOOP
  RANDOM_PERMUTES,                          // a RANDOM_GENERATION program that permutes the rows of its input (random_shuffle, PERMUTATION) of at least two rows and one element: a streamed lane runs the stages of randomPermutationStages over a computed-address index scratch and asks SELECT, LOOP and WHEN under PER_LANE (Walk::permutationStage), and a whole-space lane carries the permutation as a loop-carried tensor, its loops cut into slices of the trace extent the lane's provider declares (randomPermutationSlices), and asks SELECT and LOOP (Walk::tensorizedPermutation)
  KV_SCATTER_BATCHED,                       // a kv_scatter dispatch with more than one (static, present) pair: every stage writes its static operand in place (KvCacheStageHooks.h:196-197, 217)
  KV_SCATTER_DYNAMIC_STATUS,                // a kv_scatter_dynamic dispatch whose mode is not 1 (the scatter mode, d.slot.iArgs[0] absent or != 1): its plan ends in the payload and code status stages, whose walk asks NARROW (KvCacheStageHooks.h:85-105, 281)
  DISPATCH_DECLINED,                        // the dispatch's own contract, plan or program carries a reason, so the translated route (the one this table transcribes) declines it on every lane before any token; programTokens answers *declared=false and a reader takes the row as NOT covered by translation. A lane whose own registered API mapping resolves the call is a separate statement of that lane and is not decided here. It gates the answer: no `when` names it
  SLOT_DYNAMIC_OUTPUT_SIZE,                 // the dispatch's slot traits carry OP_TRAIT_DYNAMIC_OUTPUT_SIZE (after the per-kind describer narrowed them, e.g. describeCompaction): admitDispatch declines it on a lane without LaneTableTraits::dataDependentExtents before it consults the kind. Decided by slotConditionsOf, for a dispatch admitted as a slot of its own and not for a part; stated as a slot rule (programSlotRules), not by a kind's entry
  // ATTENTION (AH = AttentionStageHooks.h, AC = impl/AttentionStageHooks.cpp, ABH = AttentionBpStageHooks.h)
  ATTENTION_FUSED_ROW,                      // the dispatch runs the fused attention row walk: not projected (AC:1141's projected branch returns first), and neither fold order's rejection holds -- attentionHostRowRejection (AC:289, the HOST_CHUNKS order) nor attentionDeviceRowRejection (AC:391, the DEVICE_BLOCK order)
  ATTENTION_PROJECTED,                      // the dispatch runs the projected staged program of dispatchAttentionFwdStages (c.projected: AH:1159-1168, AC:638)
  ATTENTION_PROJECTED_CONTRACT_STEP,        // some step of the projected program is a CONTRACT (step.math.primitive, ABH:106-110)
  ATTENTION_PROJECTED_REDUCE_STEP,          // some step of the projected program is a REDUCE (step.math.primitive, ABH:111-121)
  ATTENTION_CACHE_WRITE,                    // a row with an active in-place KV cache (c.gguf): two cache-write stages precede the primary stage of a per-position lane (AC:79-91) and write an input in place (AH:877-880); a whole-space lane's one composed stage writes each updated cache once (attention_whole::writeCache). Both require a lane that writes an input in place (LANE_INPUT_WRITE)
  // ATTENTION_BP
  ATTENTION_BP_CONTRACT_STEP,               // some step of the staged workspace program is a CONTRACT (step.math.primitive, ABH:106-110)
  ATTENTION_BP_REDUCE_STEP,                 // some step of the staged workspace program is a REDUCE fold (step.math.primitive, ABH:111-121)
  // CONVOLUTION
  CONVOLUTION_ACCUMULATES,                  // every convolution but im2col folds into an accumulator in a LOOP: a scheduled MAC loop (admitScheduledConvolution, RowDispatchTemplates.h:1166-1168), a separable chain's parts, col2im's scatter-add (admitColumns, :1068-1069)
  CONVOLUTION_SEPARABLE_CHAIN,              // a separable convolution chained with its pointwise stage (isSeparableConvolutionWithPointwise): its plan-owned intermediate is held in the whole-space value table on a whole-space lane, which must register RESHAPE (RowDispatchStages.cpp programStages)
  CONVOLUTION_PREFIX_SNAPSHOT,              // a causal convolution that also writes its per-prefix history snapshots (causal_conv1d_with_prefix: one dispatchConvolutionOutputs schedule is ConvolutionCarry::PREFIX): the slots beyond actualLen are untouched, so a lane that stores per position asks WHEN for the stage (a masked per-lane store, admitCarriedConvolution, RowDispatchTemplates.h) and a lane that stores each output whole SELECTs the pre-zeroed zero there (the SELECT and FILL every causal stage already asks, so no token is added)
  // WINDOW
  WINDOW_POOLING,                           // the window program is a pooling program (d.window.pooling): every pooling stage runs the ordered tap LOOP, and no resize stage runs one (PoolingTemplates.h:154-352, ResizeTemplates.h:203-371)
  // MATMUL
  MATMUL_STAGED_READS_REAL_OUTPUT,          // a staged program with a part that reads a sibling node's real output: the lane must read back an output it wrote (RowDispatchStages.cpp:375-378, the one read of LaneTableTraits::outputReadBack)
  // DTYPE
  FILL_COMPUTE_DIFFERS_FROM_STORAGE,        // a constant fill whose compute type differs from its storage
  MATMUL_COMBINE_WIDENS,                    // some staged combine reads a storage type other than the compute type (RowDispatchTemplates.h:1595-1601)
  MATMUL_COMBINE_NARROWS,                   // some staged combine writes a type other than the compute type (RowDispatchTemplates.h:1603-1610)
  UPDATER_STORAGE_NARROW,                   // the updater's storage is HALF / BFLOAT16: every role widens on read, narrows on write (UpdaterStageHooks.h:103-129, OptimizerUpdaterContract.h:340)
  UPDATER_DOUBLE_STEPS,                     // optimizerUpdaterUsesDoubleSteps: a FLOAT32 update with a native double step (ada_max; the tensor bias correction) (OptimizerUpdaterContract.h:79-84, 375-389)
  UPDATER_HYPER_WIDENS,                     // some tensor hyperparameter's conversion to the storage type is a WIDEN (OptimizerUpdaterContract.h:343-345, UpdaterStageHooks.h:103-129)
  UPDATER_HYPER_NARROWS,                    // some tensor hyperparameter's conversion to the storage type is a NARROW (OptimizerUpdaterContract.h:343-345, UpdaterStageHooks.h:103-129)
  SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE,  // the spatial transform's lane compute type differs from its storage type (SpatialTransformStageHooks.h:380-382)
  KV_OUTPUT_STORAGE_INTEGRAL,               // a kv_cache_update / kv_scatter dispatch whose storage d.storage is an integer or BOOL type: writeOutput asks NARROW (KvCacheStageHooks.h:510-511)
  KV_INPUT_WRITE_NARROWS,                   // a KV stage writes an in-place-written input stored as an integer or BOOL type that differs from the stage's compute type (KvCacheStageHooks.h:449-450: kv_scatter batched statics, kv_scatter_dynamic caches and position)
  PAGED_KV_APPEND_NARROWS,                  // a paged_kv_append scatter narrows into its pool: newKeysType != keyPoolType or newValuesType != valuePoolType (PagedKvAppendStageHooks.h:77-80)
  VISION_MERGE_NARROWS_VISION,              // vision_embedding_merge's vision storage differs from its output storage (VisionEmbeddingMergeStageHooks.h:140)
  // SHAPE
  REDUCE_EXTENT_PADDED,                     // the presented reduced extent exceeds the reduced count (a REDUCE output, a NORM main pass, a LOSS_REDUCTION pass fold: admitGeometry)
  REDUCE_EXTENT_NOT_POWER_OF_TWO,           // the presented reduced extent is not what an expanded fold pads to (the same three, and a whole MATMUL program's pass fold over its K axis)
  PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO,   // some presented SUM fold of the row (a MAP fold output, a NORM parameter gradient) folds an extent an expanded fold pads
  VISION_MERGE_HAS_VISION_TOKENS,           // vision_embedding_merge's vision operand has a non-empty sequence axis (inputs[1].shape[1] != 0): only then does admission build the merge and ask SELECT (VisionEmbeddingMergeStageHooks.h:91, 99-103, 170)
  ATTENTION_MULTI_ROW_QUERY,               // a fused attention row whose query has more than one row (c.seqQ != 1): the host row kernel declines it (AttentionStageHooks.cpp:199-202)
  ATTENTION_UNPACKED_RANK3_QUERY,           // a fused attention row with an unpacked rank-3 query: the host row kernel takes rank 4 only (AttentionStageHooks.cpp:205-208)
  MATMUL_PASS_ORDER_NOT_STREAMABLE,         // an own contraction whose passes fold in a native order (dispatchFoldOrder: nativeOrderOf over the row and K, RowDispatchStages.cpp:76-91) with non-power-of-two lanes or group, or spread over no block: a position lane cannot stream it (KernelTemplates.h:7101-7105)
  SCAN_PADDED_TILES_EXCEED_INT64,           // a scan that a device-block fold order tiles (not the affine-only expansion, count > 0) whose padded tile geometry exceeds INT64 over the block resolveScanBlock resolves (ScanStageHooks.h:87-94, ScanBlock.cpp:71-105)
  EINSUM_WHOLE_OPERAND_SUM,                 // some one-operand einsum stage folds contracted labels of more than one element down to one output element: planned only in the host fold order (CarriedStageHooks.cpp:298, 314-315)
  COMPACTION_SELECT_OPERANDS_DIFFER,        // a selection-form program whose held condition shape (the dim-0 mask laid out as [N, 1, ..., 1], else the condition's own), x or y differs from the output shape: the whole-operand selection BROADCASTs (wholeOperandSelectionTokens, selectionConditionShape)
  NORM_MAIN_CAN_CHUNK,                      // a NORM main pass that some host folds in more than one threadRange chunk: the row has no native row kernel (normRowHasNativeRowKernel), every axis is normalized, and ThreadsHelper::numberOfThreads(64, count) > 1 (count >= 2048). The real chunk count is the host's (nativeCpuNormOrder reads env_maxThreads), so this is "can be", stated for the host fold order only (dispatchFoldOrder, RowDispatchStages.cpp NORM case)
  NORM_PARAM_CAN_CHUNK,                     // some NORM parameter gradient folds in more than one chunk: the row has a native row kernel and layerNormParamChunks(normParamSumCount(contract, like)) > 1 (65 or more summed positions), on either fold order (normParamOrderCanChunk, nativeNormParamOrder); a composite row's gradients fold the generic reduce engine's unchunked order
  REDUCE_CAN_CHUNK,                         // a REDUCE output that some host folds in more than one threadRange chunk: no MOMENTS pass, at least one pass that is not an index pass, every axis reduced (axes.size() == inputShapes.at(0).size()), and ThreadsHelper::numberOfThreads(64, count) > 1. "Can be", stated for the host fold order only: nativeCpuReduceOrder reads env_maxThreads, and passFoldOrder keeps the chunks of every pass but a MOMENTS one (dispatchFoldOrder, RowDispatchStages.cpp REDUCE case)
  LOSS_CAN_CHUNK,                           // a LOSS_REDUCTION dispatch with at least one pass whose count is positive and ThreadsHelper::numberOfThreads(64, count) > 1: some host folds it in more than one threadRange chunk (nativeCpuLossOrder reads env_maxThreads). Host fold order only (dispatchFoldOrder LOSS_REDUCTION case)
  MAP_FOLD_CAN_CHUNK,                       // a MAP fold output (kernelExprMapFolds) that sums every axis of the plan's space (output.sumAxes.size() == plan.space.size()) over kernelExprMapFoldCount(plan, k) elements with ThreadsHelper::numberOfThreads(64, count) > 1: some host folds it in more than one chunk (hostMapOrder reads env_maxThreads). Host fold order only (dispatchFoldOrder MAP case)
  RANDOM_WALKS,                             // a RANDOM_GENERATION dispatch whose plan is ok (randomFamilyPlanOf) and whose output has at least one element, so admitFamilyStage walks the program; an empty output admits with no walk and no token
  // LANE (the probe's path axes)
  REDUCE_EXPANDED,                         // the lane's REDUCE token is EXPAND (a fact of the token mode: the same for a dispatch and its parts); on a whole-space lane that EMITs REDUCE and declares kExpandsOrderedReduce (MLX), also a call whose fold order is not trivial (kernel_templates::reduceExpands, which admission hands in per call: RowDispatchTemplates.h reduceExpandedCallFacts). A reader of such a lane takes it as CONDITIONAL on the order
  CONTRACT_EXPANDED_FOR_CALL,               // the lane expands CONTRACT for THIS call: exactly the boolean admission branches on. MATMUL: the whole lane's SUPPLY_WHOLE_CONTRACT branch (RowDispatchTemplates.h:1477) and the position lane's `expand` (KernelTemplates.h:7046 over RowDispatchTemplates.h:1748-1749). The staged attention programs (ATTENTION's projected program, ATTENTION_BP): attention_bp_stage::contractExpands over the program's CONTRACT steps (AttentionBpStageHooks.h:44-55, 107), the same `expand` of admitStreamedContract. An EINSUM contraction stage (CarriedStageHooks.h:686-689): dispatchExpandsContract over POSITION_VECTORS = `!tables.tensors.emitsContract(ContractGeometry::POSITION_VECTORS)` (RowDispatchTemplates.h:2933-2936). Decided per dispatch by the caller's ProgramLaneConditionProvider, never by the lane's token mode alone: an EMIT lane expands a SERIAL_FMA call or one whose tuple it does not cover
  // LANE (what the lane's type can do: no token states these, admission reads them from the Lane type or from
  // LaneTableTraits)
  LANE_INDEX_BRIDGE,                        // LaneIndexBridge<Lane>::available: a scalar index converts to a value and back exactly (RowDispatch.h:2359-2361)
  LANE_INPUT_WRITE,                         // LaneInputWrite<Lane>::available: the lane writes an input tensor in place (RowDispatch.h:2402-2404)
  LANE_OUTPUT_READ,                         // LaneTableTraits::outputReadBack = HasOutputRead<Lane>: the lane reads back an output it wrote (KernelTemplates.h:2271-2274, :2677)
  LANE_TENSORIZED_CARRIED_REGION,           // HasTensorizedCarriedRegion<Lane>: the lane has a TensorizedCarriedRegionProvider (CarriedStageHooks.h:139-142)
  LANE_NATIVE_SCAN_REGION,                  // scan_stage::native::HasNativeScanRegion<Lane>: the lane declares admitNativeScan + emitNativeScan, so SCAN admission takes the lane's native route on either presentation and that route ends in the lane's own per-call admitNativeScan answer (ScanStageHooks.h:415-456, 507-508)
  LANE_FOLD_ORDER_HOST_CHUNKS,              // LaneTableTraits::foldOrder == LaneFoldOrder::HOST_CHUNKS (KernelTemplates.h:2224, :2278)
  LANE_FOLD_ORDER_DEVICE_BLOCK,             // LaneTableTraits::foldOrder == LaneFoldOrder::DEVICE_BLOCK: the other value, named because a `when` has no negation
  LANE_CHUNKED_FOLD,                        // kernel_templates::LaneChunkedFold<Lane>::value (KernelTemplates.h: LaneHasParallelChunks || LaneFoldsChunksInProgram): the lane folds an order of more than one threadRange chunk. Asked by admitStreamedReduce, admitStreamedLossReduction, admitKernelExprMapFold, admitStreamedNormPasses and admitStreamedNormParamOutput when the order carries more than one chunk. Read on the lane type ADMISSION runs on (the registered table's lane), which for some engines is a metadata lane and not the emitting lane
  // LANE (COMPACTION and the slot rule)
  LANE_DATA_DEPENDENT_EXTENTS,              // LaneTableTraits::dataDependentExtents (Lane::table().traits): the lane's backend sizes a data-dependent result extent at run time. Registration data on the table's traits, not a Lane-type trait; read by admitDispatch (RowDispatchTemplates.h) and by familyStages of COMPACTION
  LANE_WHOLE_SPACE_COORDINATES_FOR_CALL,    // the lane defines the whole-space coordinates hook (HasWholeSpaceCoordinates<Lane>) and its answer for THIS call is empty: lane.wholeSpaceCoordinatesReason(dispatchCompactionProgram(d).c).empty() (admitFamilyStage of COMPACTION). Decided per dispatch by the caller's ProgramLaneConditionProvider
  COMPACTION_SELECT_BY_OPERANDS_FOR_CALL,   // the lane runs the selection form on whole operands for THIS call: exactly indexed_write::wholeOperandSelection(tables, dispatchCompactionProgram(d), CompactionPart::SELECT). Decided per dispatch by the caller's ProgramLaneConditionProvider. A real lane holds exactly one of the two SELECT facts for a selection-form call; a renderer that enumerates every subset of the named LANE conditions also prints the sets that hold neither and both, which are not real lanes
  COMPACTION_SELECT_BY_POSITION_FOR_CALL,   // the complement for a selection-form call: the lane keeps the per-position form (admitFamilyStage of COMPACTION). Named because a `when` has no negation. The same remark on enumerated "neither" and "both" lane sets applies
  // LANE (the expression half: a token mode of the lane's tensor table that changes which expression graphs admission asks)
  OFFSET_EXPANDED,                          // the lane's OFFSET token is EXPAND (TensorLaneTable::mode(TensorOp::OFFSET) == EXPAND): kernel_templates::admitOffset then walks affineOffsetGraph through the lane's expression table. The same fact for a dispatch and its parts. Read only by programExprSources (the token half states OFFSET itself)
  LANE_FLOAT_ONLY_INDEX_ARITHMETIC,         // LaneTableTraits::floatOnlyIndexArithmetic (Lane::table().traits): the lane computes index arithmetic only in FLOAT32 (oneDNN Graph), so row_dispatch::positionIndexType binds a position program's index graph in FLOAT32 instead of INT32 when its flat extent is at most 2^24. Registration data on the table's traits. Read only by programExprSources (the compute type of the position kinds' index sources)
  LANE_GUARD_NORMALIZED_INT32_CONTROLS,     // LaneTableTraits::guardNormalizedInt32Controls (Lane::table().traits): the lane is handed every guard-normalized position control as an INT32 operand, so row_dispatch::positionControlType / positionIndexType read such a control as INT32 whatever its storage. Registration data on the table's traits. Read only by programExprSources (the compute type of the position kinds' index sources)
  BELOW_EXPANDED,                           // the lane's BELOW token is EXPAND (TensorLaneTable::mode(TensorOp::BELOW) == EXPAND): kernel_templates::admitBelow then walks belowLessGraph(width) through the lane's expression table at lane.boundCompute(), and admitGeometry's lane overload asks it wherever a whole-space reduction masks a padded or expanded axis (a REDUCE row, a NORM main pass and parameter-gradient fold, a MATMUL pass fold, a LOSS_REDUCTION pass fold, a MAP fold output's presented fold), once more in the INT64 position region for an emitted padded position-carrier pass. The same fact for a dispatch and its parts. Read only by programExprSources (the token half states BELOW itself)
  // LANE (per call: decided for THIS dispatch by admission's own predicate, handed in as programAdmissionOn's
  // callFacts or by a ProgramLaneConditionProvider; appended so every earlier ordinal is unchanged)
  FOLD_ORDER_CHUNKED_FOR_CALL,              // dispatchFoldOrderChunked(d, traits) (ProgramAdmission.h, RowDispatchStages.cpp): some stage of THIS MAP / REDUCE / NORM / LOSS_REDUCTION call folds, through a pass that reaches the chunk fold, a native order of more than one threadRange chunk -- exactly the order the chunk guards of admitKernelExprMapFold, admitStreamedReduce, admitStreamedNormPasses, admitStreamedNormParamOutput and admitStreamedLossReduction test. The *_CAN_CHUNK bound named beside it in a block is the machine-independent "can be" a coverage reader keeps; this is the call's own order (the host's thread count), so the block declines exactly the calls admission declines. Named only by the per-position entries (a whole-space presentation has no chunk guard)
  CONTRACT_STATEMENT_USED_FOR_CALL,         // a MATMUL call on a per-position lane asks the lane's CONTRACT statement (legality(CONTRACT): its mode and the admission device's requirements): every call but one the lane expands while its CONTRACT is EMIT, where admitStreamedContract runs admitContractProgramGraphs and never asks legality(CONTRACT) (its up-front mode check passes EMIT). `!(expand && mode(CONTRACT) == EMIT)`, expand being the call's CONTRACT_EXPANDED_FOR_CALL. A call the lane does not expand always uses it, so an enumerated lane set holding neither this nor CONTRACT_EXPANDED_FOR_CALL is not a real lane. On a whole-space lane: the call does not have every contraction region resolved by the lane's API mappings (`!row_dispatch::wholeContractRegions(tables, d).allMapped`); an all-mapped call runs admitContract's admitContractProgramGraphs branch, which asks no CONTRACT
  // LANE (the position region of an expanded OFFSET / BELOW; appended so every earlier ordinal is unchanged)
  LANE_INDEX_REGION_INT32,                  // LaneTableTraits::indexRegionTypes holds INT32 (Lane::table().traits): the lane binds the INT32 position region (indexRegionTypes(ambient, INT32), kernel_templates::choosePositionType step 2) from every ambient binding it accepts. Registration data on the table's traits, proven equal to the lane's own bindTypes by the catalog gate (LANE_INDEX_REGION_DECLARATION). Read by coverage, never by admission
  LANE_INDEX_REGION_INT64,                  // LaneTableTraits::indexRegionTypes holds INT64: the same fact for the INT64 position region
  // LANE (per call; appended so every earlier ordinal is unchanged)
  MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL,     // row_dispatch::wholeMatmulViewAddressing(tables, d).addressed() (RowDispatchTemplates.h): on THIS whole-space lane some whole-presented operand view is neither a direct reshape nor resolved by one of the lane's static presentation mappings, or the output view is neither direct nor resolved through its inverse presentation -- exactly when admitWholeMatmulPresentation asks OFFSET, TAKE, BROADCAST, NARROW and the view index graphs. Named beside MATMUL_WHOLE_VIEW_INDIRECT (the mapping-blind bound a coverage reader keeps; addressed implies indirect), so the block holds exactly the calls admission addresses
  // ATTENTION on a whole-space lane (attention_whole, AttentionWholeTemplates.h; appended so every earlier ordinal is unchanged)
  ATTENTION_WHOLE_DECLINED,                 // attention_whole::planOf(d) names a reason: an operand layout / rank / dtype / bias the whole-tensor composition does not address, or an aux output it cannot place (a projected row, an active in-place KV cache and a bias wider than the key extent are composed). A supported contract only: an unsupported one is DISPATCH_DECLINED on every lane. The whole presentation declines it; the per-position presentation answers by its own conditions
  ATTENTION_WHOLE_BOUNDED,                  // a composable attention row with a causal or sliding-window key exclusion (c.causal || c.window > 0): the whole composition builds the exclusion mask from OFFSET coordinate grids in the INT64 region
  ATTENTION_WHOLE_PAST_GATHER,              // a composable attention row over a split past / current KV buffer (c.dualBuffer with a non-empty past): the whole composition joins the two buffers with OFFSET coordinate grids and TAKE gathers
  ATTENTION_WHOLE_BIAS_PREFIX,              // a composable attention row whose additive bias has more columns than the key extent (native applies the leading seqK columns): the whole composition takes that column prefix with OFFSET coordinate grids and a TAKE gather
  // NORM (a windowed normalization; appended so every earlier ordinal is unchanged)
  NORM_WINDOWED,                            // a normalization whose passes fold each position's own clipped window of the normalized axis (NormContract::windowed(): lrn, lrn_bp; NormProgram::windowed). The whole-space presentation declines it on every lane (admitNorm: no whole-space token states a clipped, zero-filled shift of a presented value). The per-position presentation runs its two window stages (normStagesOf, admitNormWindowStage) in the serial order {1, 1, 1, 0}, so the chunk bounds NORM_MAIN_CAN_CHUNK / NORM_PARAM_CAN_CHUNK are never stated for it, and asks the exact scalar index/value bridge (LANE_INDEX_BRIDGE) the tap count crosses to BELOW's bound by
  // NORM (a row-statistics normalization; appended so every earlier ordinal is unchanged)
  NORM_ROW_STATISTICS,                      // a normalization that keeps each row's statistics and folds them across the rows or reads them back at every element (NormContract::distillation(): distillation_kl_loss, which folds them across the rows -- NormProgram::rowFolds -- and its gradient distillation_kl_loss_grad, which stores the student's and teacher's gradients per element). The whole-space presentation declines it on every lane (admitNorm: no whole-space token folds a presented value through a declared {lanes, group} tree, reads a presented value at a per-row data-dependent position or presents an element's class as a value). The per-position presentation runs its stages (normStagesOf: the loss's row statistics then its rows fold, the gradient's one row stage; admitNormRowStatistics) over the declared block trees (nativeNormOrder, and for the loss nativeNormRowsOrder), which carry no chunk, so neither chunk bound is stated for it
  NORM_ROW_STATISTICS_GATHERS,              // a row-statistics normalization whose hard-label operand is wired (NormProgram::hasGather() / positionInput: distillation_kl_loss or its gradient with alpha < 1 and labels): the loss's row reads its logit at the data-chosen class and the gradient's element reads its own class as a value, so the per-position presentation asks the exact scalar index/value bridge (LANE_INDEX_BRIDGE) the class position crosses by -- to an address, or to a value
  // TOKEN (the stored-rows readers; appended so every earlier ordinal is unchanged)
  TOKEN_STORED_ROWS,                        // the sampler reads STORED probability rows (probability_row_sample / speculative_verify, ADR-0188 decision 3): the gathered reads are TAKEs at the flat block offsets
  // LANE (the whole-space NORM lowerings; appended so every earlier ordinal is unchanged)
  LANE_WHOLE_SPACE_NORM_READY,              // TensorLaneTable::isWholeSpaceNormReady() (Lane::table().traits through KernelLane::derivedTraits): the lane's whole-space NORM lowerings -- the windowed families' window-fold path and the row-statistics families' tree/gather path (emitNorm's flag-admitted branches, U26 unit 2) -- are implemented, so admitNorm's two declines lift for it when its token table also maps the four whole-space norm tokens. Registration data on the table, not a Lane-type trait
  SCAN_FLOATING_MONOID_FOLD,                // DTYPE (stated after the LANE block so no ordinal moves): a scan with a monoid SERIAL step (every expansion but CUMPROD_BP_SCAN) whose accumulator is floating and whose line has at least one element. On a device-block fold order the tensorized route folds it in native's tiled Kogge-Stone association (scan_stage::tensorized::foldsTiled, tiledKoggeStoneScan), which RESHAPEs the line into tiles and BROADCASTs the carries
  // ROW (ADR-0194; appended so every earlier ordinal is unchanged)
  READS_SHAPE_TABLE,                        // the program reads its extents from the dispatch's SHAPE_TABLE runtime operand (RuntimeShapeTable.h; ScatterIndexProgram::runtimeExtents): the per-position presentation decomposes every operand position through those extents (row_dispatch::readShapeTableExtents, DispatchIO::inputCoordinates / outputCoordinates), so it asks the exact scalar index/value bridge (LANE_INDEX_BRIDGE) the table's words cross by to an address
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_FOLDS_ORDER_FREE_INDEX_WHOLE,        // LaneTableTraits::foldsOrderFreeIndexWhole (kernel_templates::LaneFoldsOrderedWhole through KernelLane::derivedTraits): the lane folds a whole presented slice, so dispatchFoldOrder gives a program of first-extreme index passes (ARGMAX / ARGMIN) the TRIVIAL order -- ADR-0182's pick is a total order, the same in every fold order. Such a call then holds no REDUCE_EXPANDED (reduceExpandedCallFacts reads that order), so its index pass is the emitted REDUCE's first-extreme pick and asks no POSITIONS / PRECEDES. A Lane-type trait
  // ROW (ADR-0194 run-time LOOP rounds; appended so every earlier ordinal is unchanged)
  RUNTIME_ROW_LOOPS,                        // a row-shaped SCATTER_INDEX program that reads its extents (READS_SHAPE_TABLE), reads row values (ScatterIndexProgram::rowValuesRead) and LOOPs over its segment's rows (rowLoops: every segment reduction but SUM's gradient): every LOOP runs the row count read at run time, so admission asks kernel_templates::requireRuntimeLoop (IndexedWriteStageHooks.h admitFamilyStage SCATTER_INDEX) on either presentation, the lane prerequisite LANE_RUNTIME_LOOP_ROUNDS
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_RUNTIME_LOOP_ROUNDS,                 // LaneTableTraits::runtimeLoopRounds (TensorLaneTable::lowersRuntimeLoopRounds through KernelLane::derivedTraits): the lane's LOOP statement lowers a run-time trip count (TensorTokenArgs::rounds, ADR-0194), so requireRuntimeLoop admits it. Registration data on the table, not a Lane-type trait
  // ROW (appended so every earlier ordinal is unchanged)
  MATMUL_STAGED_LOOPS,                      // a staged program that repeats a stage range (RowDispatch::matmulLoops: a RowGraph LOOP node's body, U7 rowgraph-loop): dispatchStages declines it on a lane whose traits run no stage loops (RowDispatchStages.cpp staged plan, LaneTableTraits::stageLoops), so the entry requires LANE_STAGE_LOOPS
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_STAGE_LOOPS,                         // LaneTableTraits::stageLoops (Lane::table().traits): the lane's executor runs a KernelStages::loops range for its trips (RowDispatch.h expandStageLoops; the reference interpreters, ReferenceKernelLane.cpp). Registration data on the table's traits, read by dispatchStages' staged plan
  // LANE (the expression half of the whole-space row-statistics norm tokens, U26 unit 2: a token mode of the lane's
  // tensor table that changes which expression graphs admission asks; appended so every earlier ordinal is unchanged)
  TREE_FOLD_EXPANDED,                       // the lane's TREE_FOLD token is EXPAND (TensorLaneTable::mode(TensorOp::TREE_FOLD) == EXPAND): admitNorm's admitNormTokenExpansions (KernelTemplates.h) then walks the presented fold pass's step, merge and finalize (kernel_templates::treeFoldWalkRejection) for every fold the whole-space normalization lowering runs through the central walk (kernel_templates::treeFoldOf). The same fact for a dispatch and its parts. Read only by programExprSources (the token half states TREE_FOLD itself)
  GATHER_ROW_EXPANDED,                      // the lane's GATHER_ROW token is EXPAND: admitNormTokenExpansions walks the slot pick's predicate (kernel_templates::gatherRowHoldsGraph, kernel_templates::gatherRowOf) after the span rule over the padded class axis. The same fact for a dispatch and its parts. Read only by programExprSources
  CLASS_POSITION_EXPANDED,                  // the lane's CLASS_POSITION token is EXPAND: admitNormTokenExpansions asks the span rule of the class positions (kernel_templates::classPositionOf walks no graph), and its decline ends admission before admitNormProgram's graphs. The same fact for a dispatch and its parts. Read only by programExprSources
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_POSITIONS_ON_NARROW_CARRIER,         // LaneTableTraits::positionsOnNarrowCarrier (ExprLaneTable::positionsOnNarrowCarrier through KernelLane::derivedTraits): the lane rests a position on its narrow carrier, so a whole-space token program holds its INDEX domain at INT32 where token_stage::tokenIndexCarrierProof holds (token_stage::wholeSpaceIndexType), and every graph token_tensor::tensorChecks lists is asked under that domain type. Registration data on the expression table
  // ROW (appended so every earlier ordinal is unchanged)
  MATMUL_STAGED_RETYPES_SCRATCH,            // a staged program with a part that reads or writes a scratch ordinal through an ADR-0141 storage view at another type (stagedScratchRetypes, RowDispatch.h): dispatchStages declines it on a lane that reinterprets no scratch value (RowDispatchStages.cpp staged plan, LaneTableTraits::retypesScratchStorage), so the entry requires LANE_SCRATCH_RETYPE
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_SCRATCH_RETYPE,                      // LaneTableTraits::retypesScratchStorage = HasScratchRetype<Lane>: the lane reinterprets a value crossing a scratch edge bit for bit at another type of its width (retypeScratch; DispatchIO::retypeScratchEdge, RowDispatchTemplates.h)
  // LANE (appended so every earlier ordinal is unchanged)
  LANE_WRITTEN_INPUTS_FIRST,                // LaneTableTraits::writtenInputsBeforeOutputs (Lane::table().traits): the lane's executor lands every written input before any output (kernelspec::wholeSpacePublishOrder, WrittenInputPublishOrder.h), so an output that is the same view as a written input is the last writer. Lifts the WHOLE RECURRENT_SCAN_COMMIT decline. Registration data on the table's traits
  // LANE (per call; appended so every earlier ordinal is unchanged)
  LANE_SERIAL_SCAN,                         // scan_stage::tensorized::runsSerialFold(lane) (ScanStageHooks.h): the whole-space lane runs native's serial floating scan primitive (HasSequentialScanAxis && scansSequentially()), so a tensorized SERIAL step with owesSerialFold(plan, traits) asks its combine graph rather than declining before it
  LANE_SERIAL_AFFINE_SCAN,                  // scan_stage::tensorized::runsSerialAffineFold(lane) (ScanStageHooks.h): the whole-space lane runs native's serial floating AFFINE scan primitive (HasSequentialAffineScanAxis && scansSequentially()), so a tensorized AFFINE_FOLD step with owesSerialAffineFold(plan) asks its affine graphs rather than declining before it
  // ROW (appended so every earlier ordinal is unchanged)
  SCATTER_UPDATE_LOOPED                     // a scatter_update program with > kScatterUpdateUnrolledEntries entries that loops over indices from SHAPE_TABLE instead of unrolling them
};
inline constexpr int kProgramConditionCount = static_cast<int>(ProgramCondition::SCATTER_UPDATE_LOOPED) + 1;

// What holds for the dispatches for which EVERY condition of `allOf` holds. A single condition is the common
// case; REDUCE needs a conjunction of a ROW condition and a LANE condition.
//   tensors / exprOps / monoids   tokens (and template-added scalar ops / template-folded monoids) added
//   declinesByPresentation        admission declines those dispatches on this presentation, unless the lane holds
//                                 at least one condition of `liftedByLane` (empty: nothing lifts it)
//   requiresLane                  admission declines those dispatches unless the lane holds EVERY one of these
// The last three are the entry's fields of the same names, restricted to the dispatches the block matches.
// `allOf` may name LANE conditions for them too (a fold order that makes a token mode a prerequisite).
// A block of an undeclared entry states declines only: its token lists are empty.
struct ProgramWhen {
  std::vector<ProgramCondition> allOf;
  std::vector<TensorOp> tensors;
  std::vector<ExprOp> exprOps;
  std::vector<ReduceMonoid> monoids;
  bool declinesByPresentation = false;
  std::vector<ProgramCondition> liftedByLane;
  std::vector<ProgramCondition> requiresLane;
};

struct ProgramPrimitiveEntry {
  RowProgramKind kind;
  ProgramLanePresentation presentation;
  // false: this (kind, presentation) is not declared yet; `undeclaredReason` says why (no spaces).
  bool declared;
  const char* undeclaredReason;
  // Always required once the program is admitted at all.
  std::vector<TensorOp> tensors;
  // Scalar ops the template emits that are not in the row's own declared expression, and monoids the
  // template folds. STAGE 0 populates the TensorOp columns only: when false the exprOps / monoids of
  // this entry and of its `when` blocks are NOT declared (not "empty") and the report prints
  // UNDECLARED for them.
  std::vector<ExprOp> exprOps;
  std::vector<ReduceMonoid> monoids;
  bool expressionColumnsDeclared;
  std::vector<ProgramWhen> when;
  // The file(s):line(s) whose checks this entry transcribes.
  const char* source;
  // What the lane must be for admission to run ANY dispatch of the kind on this presentation, stated for a
  // declared and for an undeclared entry alike (both name LANE conditions only):
  //   declinesByPresentation  admission declines every dispatch of the kind on this presentation, unless the
  //                           lane holds at least one condition of `liftedByLane` (empty: nothing lifts it)
  //   requiresLane            admission declines every dispatch unless the lane holds EVERY one of these
  //   undeclaredForLane       admission takes ANOTHER route, which this entry does not transcribe, on a lane that
  //                           holds any one of these: the entry makes no statement for that lane (it answers
  //                           "not declared yet"), although it is declared for every other lane
  // A lane that passes all three is answered by the rest of the entry: its tokens, or "not declared yet".
  bool declinesByPresentation = false;
  std::vector<ProgramCondition> liftedByLane;
  std::vector<ProgramCondition> requiresLane;
  std::vector<ProgramCondition> undeclaredForLane;
};

// One entry per (kind, presentation) of every program kind (RowProgramKind::NATIVE has no program and
// no entry), declared or not. Ordered by kind ordinal, WHOLE before POSITION.
const std::vector<ProgramPrimitiveEntry>& programPrimitiveTable();
// The entry for (kind, presentation); throws for NATIVE / an out-of-range kind.
const ProgramPrimitiveEntry& programPrimitives(RowProgramKind kind, ProgramLanePresentation presentation);
// The slot rules: statements about a dispatch admitted as a slot of its own, whatever its kind and on either
// presentation, because admission declines it (admitDispatch) before it consults the kind. Each is a ProgramWhen
// whose `allOf` names ROW conditions decided by slotConditionsOf and whose `requiresLane` names the LANE conditions
// the lane must hold; no other field is used. A rule applies to the dispatch and not to the parts of a staged
// dispatch (a part never passes through admitDispatch), and it joins the declines of the (kind, presentation)
// entry: a dispatch of a kind with no declared entry that holds a rule the lane lacks answers
// LANE_PREREQUISITE_DECLINES, not KIND_UNDECLARED.
const std::vector<ProgramWhen>& programSlotRules();

const char* programConditionName(ProgramCondition condition);
ProgramConditionSource programConditionSource(ProgramCondition condition);
const char* programConditionSourceName(ProgramConditionSource source);
// The scope of a LANE condition: "TYPE" when it is a fact of the lane's type (and its registered table), "PER_CALL"
// when the lane decides it for each call (CONTRACT_EXPANDED_FOR_CALL, LANE_WHOLE_SPACE_COORDINATES_FOR_CALL,
// COMPACTION_SELECT_BY_OPERANDS_FOR_CALL, COMPACTION_SELECT_BY_POSITION_FOR_CALL). "-" for a condition that is not
// a LANE condition.
const char* programLaneConditionScopeName(ProgramCondition condition);
// The exclusive group of a LANE condition, the set of conditions of which a real lane holds exactly one:
// "FOLD_ORDER" (the two LANE_FOLD_ORDER_* conditions), "COMPACTION_SELECT" (the two COMPACTION_SELECT_* conditions),
// "-" for every other condition. A renderer that enumerates the subsets of the LANE conditions a line names also
// prints the subsets that hold none or several of a group; those are not real lanes.
const char* programLaneConditionGroupName(ProgramCondition condition);
const char* programLanePresentationName(ProgramLanePresentation presentation);

// The ROW / DTYPE / SHAPE conditions that hold for `d`, sorted, unique. Decided from the
// lane-independent dispatch only: it takes and reads no lane, table, device or admission state.
std::vector<ProgramCondition> programConditionsOf(const RowDispatch& d);

// The LANE conditions that hold for one dispatch of a lane: a plain function object over the dispatch,
// reading declared data only (the lane's tables and traits, the dispatch's rows, the device profile)
// and running no admission. programTokens calls it for the dispatch it answers and, for a staged
// dispatch (MATMUL_STAGED), for each of its parts, because a part is admitted as a dispatch of its own.
using ProgramLaneConditionProvider = std::function<std::vector<ProgramCondition>(const RowDispatch&)>;

// The tokens `d` needs on a lane of `presentation`: the entry's base tokens plus every `when` whose
// conditions all hold in programConditionsOf(d) united with `laneConditions` and `provider(d)`. Sorted in
// TensorOp ordinal order, unique. `*declared` (if non-null) is false when the (kind, presentation) is not
// declared, in which case the result is empty and says nothing.
//
// A dispatch holding DISPATCH_DECLINED (its own contract, plan or program carries a reason, so the
// translated route declines it on every lane before any token) is a DECLINE known from the dispatch, whatever
// its kind: it answers `*declared == false` and empty although its (kind, presentation) is declared, because
// the table has no decline outcome yet. Unlike an undeclared entry it is not "unknown": a reader takes the
// row as NOT covered by translation. This table states the translated route only, as every entry does: a
// whole-space lane whose registered API mapping resolves the call admits it without asking a token
// (RowDispatchTemplates.h admitSlot), and that mapping is the lane's own declaration, read separately.
//
// A STAGED dispatch (MATMUL_STAGED) runs exactly its parts and combines, so its answer is the union of
// programTokens over d.matmulParts (each with `laneConditions` and its own provider(part)) and of the
// entry's combine blocks. It FAILS CLOSED: if any part answers undeclared (its (kind, presentation) is
// undeclared, or it holds DISPATCH_DECLINED), the whole answer is `*declared == false` and empty, never a
// partial union. A part is answered from the conditions admitStage decides, because a part is admitted
// through admitStage alone; a condition admitSlot decides (a block-quantized input on a kind other than
// MATMUL is DISPATCH_DECLINED) holds for the dispatch programConditionsOf / programTokens is asked about and
// not for its parts. A part that throws (its conditions, its
// provider answer, its entry lookup) is not caught: the exception propagates to the caller unchanged, so a
// defect is reported as a defect and never as an undeclared part.
std::vector<TensorOp> programTokens(const RowDispatch& d, ProgramLanePresentation presentation,
                                    const std::vector<ProgramCondition>& laneConditions,
                                    const ProgramLaneConditionProvider& provider, bool* declared);

// What the table states for one dispatch on one presentation. programTokens folds every state but DECLARED
// into `*declared == false`; a reader that must tell "no statement yet" from "not covered" asks this.
//   DECLARED                `tokens` is the complete list the dispatch needs (possibly empty)
//   KIND_UNDECLARED         the (kind, presentation) entry is not declared yet, or the lane holds a condition
//                           of the entry's `undeclaredForLane`: no statement
//   STAGED_PART_UNDECLARED  a staged dispatch with a part whose entry is not declared yet, and no declined
//                           part: no statement
//   DISPATCH_DECLINED       DISPATCH_DECLINED holds for the dispatch: not covered by translation on any lane
//   PRESENTATION_DECLINES   the entry, or a `when` block that matches the dispatch, declines it on this
//                           presentation and the lane holds none of the conditions that lift it: not covered
//                           by translation there
//   LANE_PREREQUISITE_DECLINES  the lane lacks a condition the entry, a `when` block that matches the
//                           dispatch, or a slot rule that matches it (programSlotRules) requires: not covered
//                           by translation on that lane
// The three declined states are decided before, and whatever, the entry's own declaration, in the order
// listed: DISPATCH_DECLINED (the same on every lane), then PRESENTATION_DECLINES, then
// LANE_PREREQUISITE_DECLINES. A part of a staged dispatch that is declined declines the dispatch, whatever
// its other parts are; the dispatch answers the first declined state in that order over all of its parts.
// `tokens` is empty in every state but DECLARED. ProgramAnswerState and the answer struct are defined in
// ProgramAdmission.h, the small header admission reads (STAGE 1), with programAnswerDeclined.
using ProgramAnswer = ProgramAdmission;
// The report spelling of a state that is not DECLARED: UNDECLARED:KIND, UNDECLARED:STAGED_PART,
// DECLINED:DISPATCH, DECLINED:PRESENTATION, DECLINED:LANE_PREREQUISITE. "DECLARED" for DECLARED (a report
// prints the token list instead).
const char* programAnswerStateName(ProgramAnswerState state);
// programTokens with the state kept. Same arguments, same rules, same exceptions.
ProgramAnswer programAnswer(const RowDispatch& d, ProgramLanePresentation presentation,
                            const std::vector<ProgramCondition>& laneConditions,
                            const ProgramLaneConditionProvider& provider);
// The LANE conditions whose value can change programAnswer(d, presentation, ...): those the (kind,
// presentation) entry names in `liftedByLane`, `requiresLane` or `undeclaredForLane`, those a `when` block names (in `allOf`,
// `liftedByLane` or `requiresLane`) when every ROW / DTYPE / SHAPE condition of the block holds for `d`, and the
// `requiresLane` of every slot rule that holds for `d`, united, for a staged dispatch, with those of its parts. Empty when DISPATCH_DECLINED holds for `d`: no
// lane fact changes that answer. Sorted, unique.
std::vector<ProgramCondition> programLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation);
// The LANE conditions a set of ProgramAdmission.h lane facts states, in ProgramLaneFact order. A clear
// FOLD_ORDER_HOST_CHUNKS bit states LANE_FOLD_ORDER_DEVICE_BLOCK (a lane always has one of the two fold orders).
std::vector<ProgramCondition> programLaneConditionsOfFacts(ProgramLaneFacts facts);
// The same with a constant provider that holds no per-call condition: `laneConditions` is then the
// caller's whole statement about its lane, applied to a dispatch and to each of its parts alike.
std::vector<TensorOp> programTokens(const RowDispatch& d, ProgramLanePresentation presentation,
                                    const std::vector<ProgramCondition>& laneConditions, bool* declared);

// One REDUCE legality question an admission asks a lane: the monoid and the accumulator DataType the lane's
// TensorLaneTable::legality(TensorOp::REDUCE, monoid, accumulator) is given. The lane answers it from per-monoid
// tables keyed by exactly this pair (coverage of the monoid by accumulator, the monoid's supply, the association
// supply and the library semantics).
//
// The question is the three-argument legality only when the call's own REDUCE is EMITted. A call whose REDUCE EXPANDs
// (REDUCE_EXPANDED held) asks TensorLaneTable::foldLegality(monoid, accumulator, expanded = true), which is
// legality(REDUCE, monoid): the monoid alone. The accumulator-keyed clauses of the three-argument legality are then not
// asked: the association supply for a float SUM / PROD, the per-monoid accumulator coverage (the coupled MOMENTS
// monoid's included) and the decline of a float MAX / MIN / ARGMAX / ARGMIN fold on a device whose float comparisons
// flush. `accumulatorAsked` is false for such a question and `accumulator` is then DataType::UNKNOWN. (The coupled
// passes' own decline in admitPasses, ONLINE_SOFTMAX or a MOMENTS pass without its extras on an EMITted REDUCE,
// likewise holds only when REDUCE_EXPANDED is not held.) A lane that is EMIT but declares kExpandsOrderedReduce
// expands a call with a non-trivial order: not modelled, only the MLX lane declares it.
struct ProgramFold {
  ReduceMonoid monoid;
  DataType accumulator;
  bool accumulatorAsked = true;
};

// The (monoid, accumulator) pairs admission asks the lane's REDUCE legality for, for `d` on `presentation` with the
// lane holding the conditions in `lane` (LANE conditions only; anything else throws), sorted by (monoid ordinal,
// accumulator ordinal), unique. Seven kinds ask (MAP, REDUCE, NORM, LOSS_REDUCTION, MATMUL, ATTENTION,
// ATTENTION_BP); every other kind asks none and answers an empty list, declared.
//
// The accumulator is the lane's bound compute type at the point of the question, expressed as the dispatch fixes it
// (LaneTypes::compute of the stage, the pass's own accumulator inside an accumulator region, INT64 for a
// position-carrier pass). A lane reports its own representation of that type through accumulatorType(); this
// function does not map it.
//
// `*declared` is false only for a fused attention row on a lane that states neither fold order (its fold list
// depends on which). A dispatch holding DISPATCH_DECLINED is not handled: the caller decides it with programAnswer.
// A lane that declines before it would ask (a position lane whose REDUCE is not EXPANDed, a whole lane whose CONTRACT
// is expanded for the call, a whole-space lane for an attention program) is answered with an empty list and
// declared == true: admission asks it nothing. The chunk gates of the streamed folds (REDUCE_CAN_CHUNK and its
// siblings) decline before the question and are stated by programAnswer, not here.
std::vector<ProgramFold> programFolds(const RowDispatch& d, ProgramLanePresentation presentation,
                                      const std::set<ProgramCondition>& lane, bool* declared);

// The LANE conditions whose value can change programFolds(d, presentation, ...): the pair list or whether the kind's
// folds are declared. Empty when DISPATCH_DECLINED holds for `d` or for a part of it. Sorted, unique.
std::vector<ProgramCondition> programFoldLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation);

// ── The expression half: the expression GRAPHS admission asks the lane's expression table to walk ──────────────
// The table does not list ExprOps per kind. For a dispatch it states the GRAPHS admission hands the lane's
// ExprLaneTable (through kernel_templates::admitGraph, checkExprLane or admitOffset), obtained from the dispatch's own
// members and from the SAME central builders the templates call (reduceStepOf / reduceMergeOf, passGraphsPerSlotOf,
// affineOffsetGraph, shiftedMapReadGraph, ...). The op set a lane is asked is DERIVED by the central walk over these
// graphs (a reader or the conformance harness runs the walk; nothing here re-implements a matcher), so the
// composition of an op, an idiom fold of a SELECT over a comparison and the integral compositions stay the walk's.
//   graph      the graph, by value (several are temporaries a template builds)
//   inputs     the input count admission binds the lane to for the graph (lane.bind(graph, inputs values))
//   predicate  the boolean-ness admission demands of the graph's root (admitGraph's `predicate`); for a graph a site
//              admits through checkExprLane alone (a MAP body, an index-read address) it is the root's own booleanness,
//              so admitGraph reaches the same walk
//   types      the LaneTypes admission binds the lane to (bindLaneTypes) immediately before it asks the graph: the
//              one struct dispatchLaneTypes returns (RowDispatch.h, included above), with every field the site binds
//              -- compute, storage, storageOnly, the row pointer (a position / index region nulls it), scalars (a
//              region clears them, a use replaces them), the device and the quantized input formats. The reader or
//              the harness binds a fresh lane to exactly this struct and walks the graph; it never derives a binding
//              of its own. Each programExprSources site builds it with the function admission itself calls
//              (dispatchLaneTypes of the stage, row_dispatch::positionTypes / indexTypes, carried::positionDomain,
//              shape_constant_hooks::rebind, the stage hooks' own typed regions) and states it explicitly: there is no
//              default that means "the dispatch's". The walk reads types.compute (integral compositions, idiom
//              classification, literal domains) and the lane's own bindTypes reads the rest.
//   site       the admission function that asks the graph, and the branch (whitespace-free, for the report)
// A graph the templates emit but never ask the lane to walk is NOT a source (admission is the definition). The `less`
// graph of kernel_templates::Emitter::below's EXPAND branch (belowLessGraph) IS one, on a lane whose BELOW token is
// EXPAND (BELOW_EXPANDED): kernel_templates::admitBelow walks it at lane.boundCompute() and checks the IOTA coverage the
// expansion builds from. It is asked exactly where admitGeometry's lane overload calls admitBelow (see the expression
// half in ProgramPrimitives.cpp, addGeometryBelowSources). positionCarrierFoldValue's start and identity literals ARE
// sources (positionCarrierGraph, admitPasses' position carrier region).
//   inputBounds  (optional) the integer bounds admission hands admitGraph for the graph's inputs (a whole-matmul
//                view's index graph: wholeMatmulIndexBounds; a position program's index graph: positionIndexBounds);
//                empty: admission passes none
struct ProgramExprSource {
  ExprGraph graph;
  int inputs = 0;
  bool predicate = false;
  LaneTypes types;
  const char* site = "";
  std::vector<ExprBound> inputBounds;
};

// The graphs admission asks the lane's expression table for `d` on `presentation`, with the lane holding the
// conditions in `lane` (LANE conditions only; anything else throws). `*declared` is true for these 46 kinds (the
// RowProgramKind values exprSourcesOfKind transcribes), false for every other kind and for a dispatch holding
// DISPATCH_DECLINED (no lane runs it by translation: no sources):
//   pilot         MAP, REDUCE, CAST, FILL, SCALAR_FILL (CAST, FILL and SCALAR_FILL ask no expression graph: an empty list)
//   contraction   MATMUL (own contraction and staged: the parts' sources in matmulExecutionOrder plus each combine's
//                 matmulCombineGraph), EINSUM, TRIANGULAR_SOLVE, LINALG (linalgGraphUses), DENSE_RECURRENCE
//   programs      NORM, LOSS_REDUCTION, ATTENTION, ATTENTION_BP
//   position      LAYOUT, EYE, SHAPE_METADATA, DTYPE_LIMIT, LINSPACE, ARITHMETIC_SEQUENCE (admitPosition), ONE_HOT,
//                 SEQUENCE_MASK, BROADCAST_SHAPE, REDUCTION_SHAPE, ROTATION, POSITION_BIAS (shape_constant_hooks); their
//                 graphs run in the index region, so a source's `types` carry the index type the stage binds, which the
//                 lane's LaneTableTraits can change (LANE_FLOAT_ONLY_INDEX_ARITHMETIC,
//                 LANE_GUARD_NORMALIZED_INT32_CONTROLS), and `inputBounds` carry positionIndexBounds
//   families      ORDER, COMPACTION, SCATTER_UPDATE, SCATTER_INDEX, TAD_SLOT_MOVE, INDEPENDENT_COPY, PAGED_KV_APPEND
//   cache / merge KV_CACHE_UPDATE, KV_SCATTER, KV_SCATTER_DYNAMIC, VISION_EMBEDDING_MERGE (the records of the named
//                 builders the stage Walks call: kv_cache_stage::kvCacheUpdateGraphOf, kvScatterGraphOf,
//                 kvScatterDynamicGroupGraphOf, kvScatterDynamicAdvanceGraphOf, kvScatterDynamicStatusGraphsOf,
//                 vision_embedding_merge_stage::visionEmbeddingMergeGraphOf; the lane's LANE_INDEX_BRIDGE and
//                 LANE_INPUT_WRITE decide which stages the Walk asks)
//   scan          SCAN, RECURRENT_SCAN, SPATIAL_TRANSFORM, and CTC (ctcLatticeGraphUses: the lattice's value graphs and the
//                 gate graphs of its lengths and row predicates, per presentation; a lane without the carried region
//                 of its presentation declines every dispatch: no source)
//   token         TOKEN_SAMPLER, TOKEN_FILTER: on a position lane, token_stage::tokenStageChecks (admitTokenProgram's graph
//                 list, then the draw row's two exact words); on a whole-space lane holding the tensorized carried
//                 region (LANE_TENSORIZED_CARRIED_REGION), token_tensor::tensorChecks (the whole-value program's graphs),
//                 each under token_stage::domainTypes; a lane that is neither (a whole-space lane without the region, a
//                 position lane without LANE_INDEX_BRIDGE) declines every dispatch (no source)
//   window        WINDOW: window_family::windowGraphUses (the GRAPH uses; the OFFSET use as the position's affine graph)
//   convolution   CONVOLUTION: convolutionGraphUses (the typed regions' GRAPH and OFFSET uses) and, on a lane with
//                 LANE_INDEX_BRIDGE, the groups==1 GEMM trial through convolutionGemmUseOrder over the lane's
//                 CONTRACT_EXPANDED_FOR_CALL
//   random        RANDOM_GENERATION: the asks of random_family::Walk<Lane, false> (RandomExprAsk), the walk admission runs.
//                 The list EQUALS the recorded run's asks by construction: both are that one walk's.
//   updater       OPTIMIZER_UPDATER: the asks of updater_stage::Walk<Lane, false> (updater_stage::ExprAsk, recorded through
//                 Walk::recordAsksTo), the walk admission runs, per planned stage; a lane without LANE_INDEX_BRIDGE on
//                 the streamed presentation asks nothing. The list EQUALS the recorded run's asks by construction.
// The stages are the planner's: every site asks dispatchStages (or the kind's own planner: dispatchAttentionFwdStages,
// dispatchAttentionBpStages, scan_stage::planOf) with the LaneTableTraits the presentation and the lane's LANE
// conditions state (wholeSpace, foldOrder, outputReadBack, dataDependentExtents, floatOnlyIndexArithmetic,
// guardNormalizedInt32Controls), and binds dispatchLaneTypes of the planned stage; a plan the planner rejects is a
// decline (no sources). The graphs come from the builders admission and emission both call (scan_stage::
// scaleByPrefixGraph, shape_constant_hooks::oneHotSuffixSizeOf / oneHotCompareTypeOf / sequenceMaskCompareTypeOf,
// spatial_transform_hooks::spatialTransformGraphOf), never a restatement.
// One rule for every kind: a dispatch whose slot carries OP_TRAIT_DYNAMIC_OUTPUT_SIZE (the condition
// SLOT_DYNAMIC_OUTPUT_SIZE) is declined by admitDispatch before any plan or graph on a lane without
// LANE_DATA_DEPENDENT_EXTENTS: it has no sources, whatever its kind (`*declared` stays the kind's own answer, so an
// undeclared kind is not reported declared by this rule). A graph after a point where admission
// declines for a reason the dispatch fixes (a pass accumulating apart with no region, an ONLINE_SOFTMAX pass on an
// emitted REDUCE, a streamed lane whose REDUCE is not EXPANDed) is not asked and not listed.
std::vector<ProgramExprSource> programExprSources(const RowDispatch& d, ProgramLanePresentation presentation,
                                                  const std::set<ProgramCondition>& lane, bool* declared);

// The same statement with the lane's per-call facts (CONTRACT_EXPANDED_FOR_CALL, and COMPACTION's two per-call selection
// forms) supplied by `provider`, as programTokens takes it: the dispatch's own per-call conditions join `lane`, and each
// part of a staged dispatch is stated under `lane` plus provider(part). A staged MATMUL is declared by both overloads
// (the four-argument one applies `lane` to the parts alike, the constant statement of programTokens' constant-provider
// form). The declared kinds, the undeclared ones and the slot rule are those of the overload above.
std::vector<ProgramExprSource> programExprSources(const RowDispatch& d, ProgramLanePresentation presentation,
                                                  const std::set<ProgramCondition>& lane,
                                                  const ProgramLaneConditionProvider& provider, bool* declared);

// The LANE conditions whose value can change programExprSources(d, presentation, ...): the source list or whether the
// kind's sources are declared. Evaluated as a subset search over ONE closed per-kind candidate list (the lane facts the
// kind's sources read, plus LANE_DATA_DEPENDENT_EXTENTS for a dispatch carrying SLOT_DYNAMIC_OUTPUT_SIZE). Empty when
// DISPATCH_DECLINED holds for `d`. Sorted, unique.
std::vector<ProgramCondition> programExprLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation);

// One subset of the named conditions and programExprSources(d, presentation, laneSet, &declared) under it. `laneSet`
// lists the subset's conditions in the named list's (sorted) order. `sources` is that subset's OWN answer, never an
// equal answer of another subset. Return false to stop the enumeration.
using ProgramExprSubsetVisitor = std::function<bool(const std::vector<ProgramCondition>& laneSet, bool declared,
                                                    const std::vector<ProgramExprSource>& sources)>;

// The same search. Then every subset of the named conditions is handed to `eachNamedSubset` in bit-mask order over the
// named list (mask 0, the empty set, first; bit i holds named[i]) until it returns false. A subset the search already
// asked is answered from the search's own answer for that lane set; any other is asked then, at its turn, so the
// enumeration stops and throws where a loop calling programExprSources per subset would. A DISPATCH_DECLINED dispatch
// names nothing and hands the visitor the empty subset (undeclared, no sources). A staged dispatch's answers are
// StagedExprSources' composition (equal to programExprSources by H4, compared under sd::Environment::isDebug). An empty
// visitor enumerates nothing.
std::vector<ProgramCondition> programExprLaneConditionsNamed(const RowDispatch& d, ProgramLanePresentation presentation,
                                                             const ProgramExprSubsetVisitor& eachNamedSubset);

// The plan-level self-check, one text (impl/ProgramPrimitives.cpp; Java sees it as kernelSpecProgramPlanSelfCheckReport):
//   PROGRAM_DISTINCT / PROGRAM_DISTINCT_ISSUES  two source lists that differ only in a node's computeCastConst or
//                      positionCarrierConst are different (the structural equality that decides whether a lane condition
//                      changes the source list tells them apart), and identical lists are the same
//   PERMUTATION_SLICES / PERMUTATION_SLICES_ISSUES  the permutation program of more rows than a trace extent holds, cut
//                      for the extent MLX's provider declares, for the unbounded extent and for the streamed stage: every
//                      slice fits its extent and the composed slices equal the one-stage permutation element by element
//                      (formatPermutationSliceReport, RandomStageHooks.h)
//   PERMUTATION_STAGE_SPACES / PERMUTATION_STAGE_SPACES_ISSUES  the stages of the streamed permutation program over several
//                      output shapes: every value of a stage is held one per position in the space the stage declares its
//                      values in (randomPermutationStageSpace, RandomStageHooks.h), and a stage whose values are not is counted
// Every `*_ISSUES count=` line is 0 when the check holds.
std::string formatProgramPlanSelfCheckReport();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PROGRAM_PRIMITIVES_H
