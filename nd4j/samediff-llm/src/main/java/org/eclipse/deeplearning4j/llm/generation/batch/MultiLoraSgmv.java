/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.llm.generation.batch;

import lombok.Getter;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Punica-style Segmented Gather Matrix-Vector ({@code SGMV}) executor for mixed-rank multi-tenant
 * LoRA serving.
 *
 * <p>Rather than zero-padding every active lane in a heterogeneous batch up to
 * {@code max(rank_i)} (and multiplying base-model lanes against zero matrices), this executor
 * partitions active batch lanes by {@code adapterId} into contiguous rank-exact segments and runs:
 * <ol>
 *   <li><b>SGMV-shrink</b>: {@code H_g = X_g @ A_k} at exact rank {@code r_k}</li>
 *   <li><b>SGMV-expand</b>: {@code Y_g += H_g @ (B_k * scale_k)}</li>
 * </ol>
 * Base-model lanes ({@code adapterId == null} or without the target projection) incur zero FLOPs
 * and zero allocations, and each active adapter's {@code (A_k, B_k)} is read once per segment.
 */
public final class MultiLoraSgmv {

    private MultiLoraSgmv() {
    }

    /** Per-call SGMV execution accounting for mixed-rank FLOP savings and telemetry. */
    @Getter
    public static final class SgmvStepStats {
        public static final SgmvStepStats EMPTY = new SgmvStepStats(0, 0, 0, 0, 0L, 0L);

        private final int totalRows;
        private final int activeAdapterRows;
        private final int skippedBaseRows;
        private final int segmentsExecuted;
        private final long actualRankWork;
        private final long paddedRankWork;

        public SgmvStepStats(int totalRows,
                             int activeAdapterRows,
                             int skippedBaseRows,
                             int segmentsExecuted,
                             long actualRankWork,
                             long paddedRankWork) {
            this.totalRows = totalRows;
            this.activeAdapterRows = activeAdapterRows;
            this.skippedBaseRows = skippedBaseRows;
            this.segmentsExecuted = segmentsExecuted;
            this.actualRankWork = actualRankWork;
            this.paddedRankWork = paddedRankWork;
        }

        public long getZeroPadWorkSaved() {
            return Math.max(0L, paddedRankWork - actualRankWork);
        }

        public double getPaddingSavingsRatio() {
            if (paddedRankWork <= 0L) {
                return 0.0;
            }
            return (double) getZeroPadWorkSaved() / (double) paddedRankWork;
        }

        public SgmvStepStats plus(SgmvStepStats other) {
            if (other == null || other == EMPTY) {
                return this;
            }
            if (this == EMPTY) {
                return other;
            }
            return new SgmvStepStats(
                    this.totalRows + other.totalRows,
                    this.activeAdapterRows + other.activeAdapterRows,
                    this.skippedBaseRows + other.skippedBaseRows,
                    this.segmentsExecuted + other.segmentsExecuted,
                    this.actualRankWork + other.actualRankWork,
                    this.paddedRankWork + other.paddedRankWork);
        }
    }

    /** Per-call telemetry for shared-input grouped LoRA {@code A * x} reuse (Strata PR #12839). */
    @Getter
    public static final class GroupedSgmvStats {
        public static final GroupedSgmvStats EMPTY = new GroupedSgmvStats(0, 0, 0, 0, 0, 0);

        private final int totalRows;
        private final int activeAdapterRows;
        private final int segmentsExecuted;
        private final int targetsApplied;
        private final int shrinkMatmulsExecuted;
        private final int unfusedShrinkMatmuls;

        public GroupedSgmvStats(int totalRows,
                                int activeAdapterRows,
                                int segmentsExecuted,
                                int targetsApplied,
                                int shrinkMatmulsExecuted,
                                int unfusedShrinkMatmuls) {
            this.totalRows = totalRows;
            this.activeAdapterRows = activeAdapterRows;
            this.segmentsExecuted = segmentsExecuted;
            this.targetsApplied = targetsApplied;
            this.shrinkMatmulsExecuted = shrinkMatmulsExecuted;
            this.unfusedShrinkMatmuls = unfusedShrinkMatmuls;
        }

        public int getShrinkLaunchesSaved() {
            return Math.max(0, unfusedShrinkMatmuls - shrinkMatmulsExecuted);
        }
    }

    /**
     * Apply mixed-rank SGMV across a shared-input projection group (e.g. {@code attn_q/k/v},
     * {@code ffn_gate/up}, or GDN {@code ssm_qkv/alpha/beta}) while computing a single fused
     * shrink projection {@code H_group = X_seg @ A_group} per active adapter segment (Strata PR #12839).
     *
     * <p>Mathematically equivalent to calling {@link #applyProjectionInPlace} for each target in
     * {@code outputsByTarget}, but gathers {@code X_seg} once, casts once, and replaces {@code G}
     * separate shrink GEMMs with one concatenated (and shared-A deduplicated) shrink GEMM.</p>
     */
    public static GroupedSgmvStats applySharedInputGroupInPlace(
            INDArray sharedInput,
            Map<String, INDArray> outputsByTarget,
            int activeCount,
            String[] adapterIds,
            MultiLoraAdapterRegistry registry) {
        if (sharedInput == null || outputsByTarget == null || outputsByTarget.isEmpty()
                || registry == null || adapterIds == null || activeCount <= 0) {
            return GroupedSgmvStats.EMPTY;
        }
        int rows = Math.min(activeCount, Math.min(adapterIds.length, (int) sharedInput.size(0)));
        if (rows <= 0) {
            return GroupedSgmvStats.EMPTY;
        }

        Map<String, List<Integer>> lanesByAdapter = new LinkedHashMap<>();
        int activeAdapterRows = 0;
        for (int i = 0; i < rows; i++) {
            String rawId = adapterIds[i];
            if (rawId == null || rawId.isBlank()) {
                continue;
            }
            String id = rawId.trim();
            MultiLoraAdapterRegistry.LoraAdapter adapter = registry.get(id);
            if (adapter == null) {
                continue;
            }
            boolean hasAnyTarget = false;
            for (String target : outputsByTarget.keySet()) {
                if (adapter.getProjection(target) != null) {
                    hasAnyTarget = true;
                    break;
                }
            }
            if (!hasAnyTarget) {
                continue;
            }
            lanesByAdapter.computeIfAbsent(id, k -> new ArrayList<>()).add(i);
            activeAdapterRows++;
        }
        if (lanesByAdapter.isEmpty()) {
            return new GroupedSgmvStats(rows, 0, 0, 0, 0, 0);
        }

        long inDim = sharedInput.rank() == 3 ? sharedInput.size(2) : sharedInput.size(1);
        int segmentsExecuted = 0;
        int targetsApplied = 0;
        int shrinkExecuted = 0;
        int unfusedShrinks = 0;

        for (Map.Entry<String, List<Integer>> entry : lanesByAdapter.entrySet()) {
            MultiLoraAdapterRegistry.LoraAdapter adapter = registry.get(entry.getKey());
            if (adapter == null) {
                continue;
            }
            List<String> validTargets = new ArrayList<>(outputsByTarget.size());
            DataType computeDtype = null;
            for (Map.Entry<String, INDArray> targetEntry : outputsByTarget.entrySet()) {
                String target = targetEntry.getKey();
                INDArray out = targetEntry.getValue();
                MultiLoraAdapterRegistry.LoraMatrixPair pair = adapter.getProjection(target);
                if (pair == null || out == null || out.wasClosed()) {
                    continue;
                }
                long outDim = out.rank() == 3 ? out.size(2) : out.size(1);
                if (pair.getInputDim() != inDim || pair.getOutputDim() != outDim) {
                    continue;
                }
                if (computeDtype == null) {
                    computeDtype = pair.getLoraA().dataType();
                }
                validTargets.add(target);
            }
            if (validTargets.isEmpty()) {
                continue;
            }

            List<Integer> lanes = entry.getValue();
            boolean contiguous = isContiguousRange(lanes);
            MultiLoraAdapterRegistry.GroupedLoraA groupedA = adapter.getOrBuildGroupedLoraA(validTargets, computeDtype);
            if (groupedA == null) {
                continue;
            }

            segmentsExecuted++;
            shrinkExecuted++;
            unfusedShrinks += validTargets.size();
            targetsApplied += validTargets.size();

            INDArray segX = gatherSegmentRows(sharedInput, lanes, contiguous, inDim);
            boolean closeSegX = !contiguous || (sharedInput.rank() == 3 && sharedInput.size(1) != 1);
            try {
                INDArray segXCast = segX.dataType() == computeDtype ? segX : segX.castTo(computeDtype);
                boolean closeSegXCast = segXCast != segX;
                try (INDArray groupedLowRank = segXCast.mmul(groupedA.getConcatenatedA())) {
                    long totalGroupCols = groupedLowRank.size(1);
                    for (String target : validTargets) {
                        MultiLoraAdapterRegistry.LoraMatrixPair pair = adapter.getProjection(target);
                        INDArray out = outputsByTarget.get(target);
                        int[] colRange = groupedA.getColumnRange(target);
                        if (pair == null || out == null || colRange == null) {
                            continue;
                        }
                        INDArray targetLowRank = (colRange[0] == 0 && colRange[1] == totalGroupCols)
                                ? groupedLowRank
                                : groupedLowRank.get(NDArrayIndex.all(), NDArrayIndex.interval(colRange[0], colRange[1]));
                        try (INDArray deltaCompute = targetLowRank.mmul(pair.getScaledLoraB(computeDtype))) {
                            INDArray delta = deltaCompute.dataType() == out.dataType()
                                    ? deltaCompute : deltaCompute.castTo(out.dataType());
                            boolean closeDelta = delta != deltaCompute;
                            try {
                                scatterAddSegmentRows(out, lanes, contiguous, delta);
                            } finally {
                                if (closeDelta && !delta.wasClosed()) {
                                    delta.close();
                                }
                            }
                        }
                    }
                } finally {
                    if (closeSegXCast && !segXCast.wasClosed()) {
                        segXCast.close();
                    }
                }
            } finally {
                if (closeSegX && !segX.wasClosed()) {
                    segX.close();
                }
            }
        }

        return new GroupedSgmvStats(rows, activeAdapterRows, segmentsExecuted,
                targetsApplied, shrinkExecuted, unfusedShrinks);
    }

    /** Function resolving the relevant {@link MultiLoraAdapterRegistry.LoraMatrixPair} from an adapter. */
    @FunctionalInterface
    public interface PairResolver {
        MultiLoraAdapterRegistry.LoraMatrixPair resolve(MultiLoraAdapterRegistry.LoraAdapter adapter);
    }

    /**
     * Apply mixed-rank SGMV in place for a named per-layer projection target (e.g.
     * {@code blk.0.attn_q}, {@code blk.0.ffn_down}).
     */
    public static SgmvStepStats applyProjectionInPlace(INDArray input,
                                                       INDArray output,
                                                       int activeCount,
                                                       String[] adapterIds,
                                                       MultiLoraAdapterRegistry registry,
                                                       String targetKey) {
        Objects.requireNonNull(targetKey, "targetKey");
        return applyInPlace(input, output, activeCount, adapterIds, registry,
                adapter -> adapter.getProjection(targetKey));
    }

    /** Apply mixed-rank SGMV in place for {@code lm_head} adapters. */
    public static SgmvStepStats applyLmHeadInPlace(INDArray finalHidden,
                                                   INDArray activeLogits,
                                                   int activeCount,
                                                   String[] adapterIds,
                                                   MultiLoraAdapterRegistry registry) {
        return applyInPlace(finalHidden, activeLogits, activeCount, adapterIds, registry,
                MultiLoraAdapterRegistry.LoraAdapter::getLmHeadAdapter);
    }

    /** Apply mixed-rank SGMV in place for {@code logits} adapters. */
    public static SgmvStepStats applyLogitsInPlace(INDArray activeLogits,
                                                   int activeCount,
                                                   String[] adapterIds,
                                                   MultiLoraAdapterRegistry registry) {
        return applyInPlace(activeLogits, activeLogits, activeCount, adapterIds, registry,
                MultiLoraAdapterRegistry.LoraAdapter::getLogitAdapter);
    }

    /**
     * Core Punica-style SGMV pass: groups active rows by adapter ID, runs exact-rank
     * {@code (X_seg @ A_k) @ B_k_scaled} per segment with zero rank padding, and accumulates
     * directly into {@code output}.
     *
     * @param input       rank-2 {@code [B, inDim]} or rank-3 {@code [B, 1, inDim]} activations
     * @param output      rank-2 {@code [B, outDim]} or rank-3 {@code [B, 1, outDim]} target to accumulate into
     * @param activeCount number of active leading batch rows
     * @param adapterIds  per-row adapter IDs (null/blank rows are skipped with zero work)
     * @param registry    adapter registry
     * @param resolver    selects the projection pair on each adapter
     */
    public static SgmvStepStats applyInPlace(INDArray input,
                                             INDArray output,
                                             int activeCount,
                                             String[] adapterIds,
                                             MultiLoraAdapterRegistry registry,
                                             PairResolver resolver) {
        if (input == null || output == null || registry == null || adapterIds == null || activeCount <= 0) {
            return SgmvStepStats.EMPTY;
        }
        int rows = Math.min(activeCount, Math.min(adapterIds.length, (int) Math.min(input.size(0), output.size(0))));
        if (rows <= 0) {
            return SgmvStepStats.EMPTY;
        }

        Map<String, List<Integer>> lanesByAdapter = new LinkedHashMap<>();
        int activeAdapterRows = 0;
        int maxRank = 0;
        for (int i = 0; i < rows; i++) {
            String rawId = adapterIds[i];
            if (rawId == null || rawId.isBlank()) {
                continue;
            }
            String id = rawId.trim();
            MultiLoraAdapterRegistry.LoraAdapter adapter = registry.get(id);
            if (adapter == null) {
                continue;
            }
            MultiLoraAdapterRegistry.LoraMatrixPair pair = resolver.resolve(adapter);
            if (pair == null) {
                continue;
            }
            lanesByAdapter.computeIfAbsent(id, k -> new ArrayList<>()).add(i);
            activeAdapterRows++;
            maxRank = Math.max(maxRank, (int) pair.getRank());
        }

        if (lanesByAdapter.isEmpty()) {
            return new SgmvStepStats(rows, 0, rows, 0, 0L, 0L);
        }

        long inDim = input.rank() == 3 ? input.size(2) : input.size(1);
        long outDim = output.rank() == 3 ? output.size(2) : output.size(1);
        long actualWork = 0L;
        int segments = 0;

        for (Map.Entry<String, List<Integer>> entry : lanesByAdapter.entrySet()) {
            MultiLoraAdapterRegistry.LoraAdapter adapter = registry.get(entry.getKey());
            if (adapter == null) {
                continue;
            }
            MultiLoraAdapterRegistry.LoraMatrixPair pair = resolver.resolve(adapter);
            if (pair == null || pair.getInputDim() != inDim || pair.getOutputDim() != outDim) {
                continue;
            }
            List<Integer> lanes = entry.getValue();
            int segLen = lanes.size();
            long rank = pair.getRank();
            actualWork += (long) segLen * rank * (inDim + outDim);
            segments++;

            boolean contiguous = isContiguousRange(lanes);
            DataType computeDtype = pair.getLoraA().dataType();
            INDArray segX = gatherSegmentRows(input, lanes, contiguous, inDim);
            boolean closeSegX = !contiguous || (input.rank() == 3 && input.size(1) != 1);
            try {
                INDArray segXCast = segX.dataType() == computeDtype ? segX : segX.castTo(computeDtype);
                boolean closeSegXCast = segXCast != segX;
                try (INDArray lowRank = segXCast.mmul(pair.getLoraA(computeDtype));
                     INDArray deltaCompute = lowRank.mmul(pair.getScaledLoraB(computeDtype))) {
                    INDArray delta = deltaCompute.dataType() == output.dataType()
                            ? deltaCompute : deltaCompute.castTo(output.dataType());
                    boolean closeDelta = delta != deltaCompute;
                    try {
                        scatterAddSegmentRows(output, lanes, contiguous, delta);
                    } finally {
                        if (closeDelta && !delta.wasClosed()) {
                            delta.close();
                        }
                    }
                } finally {
                    if (closeSegXCast && !segXCast.wasClosed()) {
                        segXCast.close();
                    }
                }
            } finally {
                if (closeSegX && !segX.wasClosed()) {
                    segX.close();
                }
            }
        }

        long paddedWork = (long) rows * (long) maxRank * (inDim + outDim);
        return new SgmvStepStats(rows, activeAdapterRows, rows - activeAdapterRows, segments, actualWork, paddedWork);
    }

    private static boolean isContiguousRange(List<Integer> lanes) {
        if (lanes.size() <= 1) {
            return true;
        }
        int base = lanes.get(0);
        for (int i = 1; i < lanes.size(); i++) {
            if (lanes.get(i) != base + i) {
                return false;
            }
        }
        return true;
    }

    private static INDArray gatherSegmentRows(INDArray input, List<Integer> lanes, boolean contiguous, long inDim) {
        if (contiguous) {
            int start = lanes.get(0);
            int end = start + lanes.size();
            if (input.rank() == 3) {
                INDArray slice = input.get(NDArrayIndex.interval(start, end), NDArrayIndex.point(0), NDArrayIndex.all());
                if (input.size(1) == 1 && slice.rank() == 2) {
                    return slice;
                }
                return slice.dup('c').reshape(lanes.size(), inDim);
            }
            return input.get(NDArrayIndex.interval(start, end), NDArrayIndex.all());
        }
        if (lanes.size() == 1) {
            int laneIdx = lanes.get(0);
            INDArray view = input.rank() == 3
                    ? input.get(NDArrayIndex.point(laneIdx), NDArrayIndex.point(0), NDArrayIndex.all())
                    : input.getRow(laneIdx);
            return view.dup('c').reshape(1, inDim);
        }
        INDArray[] rows = new INDArray[lanes.size()];
        try {
            for (int i = 0; i < lanes.size(); i++) {
                int laneIdx = lanes.get(i);
                INDArray view = input.rank() == 3
                        ? input.get(NDArrayIndex.point(laneIdx), NDArrayIndex.point(0), NDArrayIndex.all())
                        : input.getRow(laneIdx);
                rows[i] = view.dup('c').reshape(1, inDim);
            }
            return Nd4j.concat(0, rows);
        } finally {
            for (INDArray row : rows) {
                if (row != null && !row.wasClosed()) {
                    row.close();
                }
            }
        }
    }

    private static void scatterAddSegmentRows(INDArray output, List<Integer> lanes, boolean contiguous, INDArray delta) {
        if (contiguous && output.rank() == 2) {
            int start = lanes.get(0);
            int end = start + lanes.size();
            output.get(NDArrayIndex.interval(start, end), NDArrayIndex.all()).addi(delta);
            return;
        }
        if (contiguous && output.rank() == 3 && output.size(1) == 1) {
            int start = lanes.get(0);
            int end = start + lanes.size();
            INDArray target = output.get(NDArrayIndex.interval(start, end), NDArrayIndex.point(0), NDArrayIndex.all());
            if (target.rank() == 2) {
                target.addi(delta);
                return;
            }
        }
        for (int g = 0; g < lanes.size(); g++) {
            int laneIdx = lanes.get(g);
            if (output.rank() == 3) {
                output.get(NDArrayIndex.point(laneIdx), NDArrayIndex.point(0), NDArrayIndex.all())
                        .addi(delta.getRow(g));
            } else {
                output.getRow(laneIdx).addi(delta.getRow(g));
            }
        }
    }
}
