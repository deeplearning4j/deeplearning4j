/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The program-condition vocabulary (libnd4j graph/kernelspec/ProgramPrimitives.h {@code ProgramCondition}) as the tests
 * read it: every condition in ordinal order, with the source {@code programConditionSource} decides it from (ROW, DTYPE,
 * SHAPE or LANE). One table for every reader:
 * <ul>
 *   <li>{@link KernelSpecCatalogConsistencyTest#programConditionVocabularyMatchesNative} compares it whole with the
 *       catalog's {@code program_conditions} section, so a condition added natively and not here (or the reverse, or a
 *       moved ordinal, or a changed source) fails on every gate pass;</li>
 *   <li>{@link KernelPrimitiveConformanceTest} validates the condition names and sources of the primitive-declaration
 *       report's {@code PROGRAM_*} and {@code ROWFACTS_LANE} lines against it.</li>
 * </ul>
 * A new condition is appended to the native enum, so it is appended here, in the same place.
 */
final class ProgramConditionSources {

    /** Condition name to source, in native ordinal order. */
    static final Map<String, String> SOURCES;

    static {
        Map<String, String> sources = new LinkedHashMap<>();
        for (String name : new String[] {"CAST_NARROWS", "FILL_VALUE_FROM_TENSOR", "FILL_VALUE_FROM_CONSTANT",
                "POSITION_READS_CONTROLS_OR_FILL_OPERAND", "POSITION_SELECTS_OWNED_READ", "POSITION_FILLS",
                "POSITION_BODY_WITHOUT_MOVEMENT", "REDUCE_FOLDS", "REDUCE_INDEX_MONOID", "REDUCE_POSITION_CARRIER",
                "SCATTER_INDEX_BASE_OPERAND", "SCATTER_INDEX_FRESH_OUTPUT", "SCATTER_INDEX_HAS_ROWS",
                "SCATTER_INDEX_FOLDS_VALUES", "SCATTER_INDEX_ACCUMULATES", "SCATTER_UPDATE_FOLDS", "SCATTER_UPDATE_CONVERTS",
                "ORDER_STAGE_READS_OPERANDS", "TOKEN_READS_MASK_OR_HISTORY", "MAP_INDEX_READ_ALL_ZERO",
                "MAP_INDEX_READ_ADDRESSED", "MAP_INDEX_READ_ID_STREAM", "MAP_INDEX_READ_SELECTS", "MAP_INDEX_READ_UNCLAMPED",
                "MAP_BODY_PROGRAM", "MAP_POSITIONS_STAGE", "MAP_BOUND_INPUT", "MAP_NARROWS_STORAGE", "MAP_SUMS_OUTPUT",
                "MAP_FOLDS_OUTPUT", "NORM_PARAM_REALIGNED", "NORM_PARAM_GRADIENTS", "LOSS_PASSES",
                "LOSS_SUMS_TO_WEIGHTS_SHAPE", "MATMUL_STAGED", "MATMUL_STAGED_SCRATCH", "MATMUL_OWN_CONTRACTION",
                "MATMUL_WHOLE_VIEW_INDIRECT", "MATMUL_PASSES", "RECURRENT_SCAN_ACTUAL_LEN", "RECURRENT_SCAN_PREFIX",
                "RECURRENT_SCAN_COMMIT", "EINSUM_REDUCTION_STAGE_FOLDS", "EINSUM_CONTRACTION_STAGE",
                "DENSE_RECURRENCE_SEQ_LEN_MASK", "DENSE_RECURRENCE_SCRATCH_EXCEEDS_INT64",
                "COMPACTION_MEMBERSHIP_ALWAYS_FALSE", "COMPACTION_MEMBERSHIP_LIVE", "COMPACTION_SELECTS",
                "COMPACTION_SCANS", "COMPACTION_GATHERS", "COMPACTION_COMPARES_KEYS", "COMPACTION_PER_POSITION_ONLY",
                "COMPACTION_COORDINATE_GATHER", "COMPACTION_SELECT_ROW_MASK", "UPDATER_TENSOR_HYPERPARAMETERS",
                "UPDATER_FILLS", "UPDATER_SELECTS", "RANDOM_DRAWS", "RANDOM_READS_OPERAND", "RANDOM_SELECTS",
                "RANDOM_LOOPS", "RANDOM_PERMUTES", "KV_SCATTER_BATCHED", "KV_SCATTER_DYNAMIC_STATUS", "DISPATCH_DECLINED",
                "SLOT_DYNAMIC_OUTPUT_SIZE", "ATTENTION_FUSED_ROW", "ATTENTION_PROJECTED",
                "ATTENTION_PROJECTED_CONTRACT_STEP", "ATTENTION_PROJECTED_REDUCE_STEP", "ATTENTION_CACHE_WRITE",
                "ATTENTION_BP_CONTRACT_STEP", "ATTENTION_BP_REDUCE_STEP", "CONVOLUTION_ACCUMULATES",
                "CONVOLUTION_SEPARABLE_CHAIN", "CONVOLUTION_PREFIX_SNAPSHOT", "WINDOW_POOLING",
                "MATMUL_STAGED_READS_REAL_OUTPUT"}) {
            sources.put(name, "ROW");
        }
        for (String name : new String[] {"FILL_COMPUTE_DIFFERS_FROM_STORAGE", "MATMUL_COMBINE_WIDENS",
                "MATMUL_COMBINE_NARROWS", "UPDATER_STORAGE_NARROW", "UPDATER_DOUBLE_STEPS", "UPDATER_HYPER_WIDENS",
                "UPDATER_HYPER_NARROWS", "SPATIAL_TRANSFORM_COMPUTE_DIFFERS_FROM_STORAGE", "KV_OUTPUT_STORAGE_INTEGRAL",
                "KV_INPUT_WRITE_NARROWS", "PAGED_KV_APPEND_NARROWS", "VISION_MERGE_NARROWS_VISION"}) {
            sources.put(name, "DTYPE");
        }
        for (String name : new String[] {"REDUCE_EXTENT_PADDED", "REDUCE_EXTENT_NOT_POWER_OF_TWO",
                "PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO", "VISION_MERGE_HAS_VISION_TOKENS", "ATTENTION_MULTI_ROW_QUERY",
                "ATTENTION_UNPACKED_RANK3_QUERY", "MATMUL_PASS_ORDER_NOT_STREAMABLE", "SCAN_PADDED_TILES_EXCEED_INT64",
                "EINSUM_WHOLE_OPERAND_SUM", "COMPACTION_SELECT_OPERANDS_DIFFER", "NORM_MAIN_CAN_CHUNK",
                "NORM_PARAM_CAN_CHUNK", "REDUCE_CAN_CHUNK", "LOSS_CAN_CHUNK", "MAP_FOLD_CAN_CHUNK", "RANDOM_WALKS"}) {
            sources.put(name, "SHAPE");
        }
        for (String name : new String[] {"REDUCE_EXPANDED", "CONTRACT_EXPANDED_FOR_CALL", "LANE_INDEX_BRIDGE",
                "LANE_INPUT_WRITE", "LANE_OUTPUT_READ", "LANE_TENSORIZED_CARRIED_REGION", "LANE_NATIVE_SCAN_REGION",
                "LANE_FOLD_ORDER_HOST_CHUNKS", "LANE_FOLD_ORDER_DEVICE_BLOCK", "LANE_CHUNKED_FOLD",
                "LANE_DATA_DEPENDENT_EXTENTS", "LANE_WHOLE_SPACE_COORDINATES_FOR_CALL",
                "COMPACTION_SELECT_BY_OPERANDS_FOR_CALL", "COMPACTION_SELECT_BY_POSITION_FOR_CALL", "OFFSET_EXPANDED",
                "LANE_FLOAT_ONLY_INDEX_ARITHMETIC", "LANE_GUARD_NORMALIZED_INT32_CONTROLS", "BELOW_EXPANDED",
                "FOLD_ORDER_CHUNKED_FOR_CALL", "CONTRACT_STATEMENT_USED_FOR_CALL", "LANE_INDEX_REGION_INT32",
                "LANE_INDEX_REGION_INT64", "MATMUL_WHOLE_VIEW_ADDRESSED_FOR_CALL"}) {
            sources.put(name, "LANE");
        }
        // Appended after the lane block, each in its own place (ProgramPrimitives.h).
        for (String name : new String[] {"ATTENTION_WHOLE_DECLINED", "ATTENTION_WHOLE_BOUNDED",
                "ATTENTION_WHOLE_PAST_GATHER", "ATTENTION_WHOLE_BIAS_PREFIX", "NORM_WINDOWED", "NORM_ROW_STATISTICS",
                "NORM_ROW_STATISTICS_GATHERS", "TOKEN_STORED_ROWS"}) {
            sources.put(name, "ROW");
        }
        sources.put("LANE_WHOLE_SPACE_NORM_READY", "LANE");
        sources.put("SCAN_FLOATING_MONOID_FOLD", "DTYPE");
        sources.put("READS_SHAPE_TABLE", "ROW");
        sources.put("LANE_FOLDS_ORDER_FREE_INDEX_WHOLE", "LANE");
        // ADR-0194 run-time LOOP rounds: the row half, then the lane half.
        sources.put("RUNTIME_ROW_LOOPS", "ROW");
        sources.put("LANE_RUNTIME_LOOP_ROUNDS", "LANE");
        // F4c stage loops.
        sources.put("MATMUL_STAGED_LOOPS", "ROW");
        sources.put("LANE_STAGE_LOOPS", "LANE");
        // The whole-space norm tokens' expression half (U26 unit 2).
        for (String name : new String[] {"TREE_FOLD_EXPANDED", "GATHER_ROW_EXPANDED", "CLASS_POSITION_EXPANDED"}) {
            sources.put(name, "LANE");
        }
        sources.put("LANE_POSITIONS_ON_NARROW_CARRIER", "LANE");
        // ADR-0141 storage views across stages.
        sources.put("MATMUL_STAGED_RETYPES_SCRATCH", "ROW");
        sources.put("LANE_SCRATCH_RETYPE", "LANE");
        // ADR-0141 "Written inputs land before outputs".
        sources.put("LANE_WRITTEN_INPUTS_FIRST", "LANE");
        // Serial scan lane capabilities.
        sources.put("LANE_SERIAL_SCAN", "LANE");
        sources.put("LANE_SERIAL_AFFINE_SCAN", "LANE");
        SOURCES = Collections.unmodifiableMap(sources);
    }

    private ProgramConditionSources() {
    }
}
