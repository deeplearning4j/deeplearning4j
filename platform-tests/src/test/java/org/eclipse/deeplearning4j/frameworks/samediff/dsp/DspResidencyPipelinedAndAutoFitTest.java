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

package org.eclipse.deeplearning4j.frameworks.samediff.dsp;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.memory.ArrayCacheMemoryMgr;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner.AdmissionReceipt;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner.CostProfile;
import org.nd4j.autodiff.samediff.execution.AutoFitAdmissionPlanner.FitRequest;
import org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor;
import org.nd4j.autodiff.samediff.execution.ExpertResidencyCache;
import org.nd4j.autodiff.samediff.execution.ExpertResidencyCache.LocalityReport;
import org.nd4j.autodiff.samediff.execution.ExpertResidencyCache.WindowLease;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController.CommittedToken;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController.LaneSpec;
import org.nd4j.autodiff.samediff.execution.PipelinedDecodeFeedbackController.StepBackend;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for {@link PipelinedDecodeFeedbackController}, {@link ExpertResidencyCache},
 * {@link AutoFitAdmissionPlanner}, and {@link DynamicShapePlanExecutor#getExecutionModeAuction()}.
 */
@DisplayName("DSP Residency, Pipelined Decode Feedback, and AutoFit Admission Tests")
public class DspResidencyPipelinedAndAutoFitTest {

    // ──────────────────────────────────────────────────────────────────────────
    // PipelinedDecodeFeedbackController
    // ──────────────────────────────────────────────────────────────────────────

    private static final class DeterministicScriptBackend implements StepBackend {
        private final int[][] scripts;
        private final int[] kvState;
        private final int[] rngState;
        int rollbackCalls = 0;

        DeterministicScriptBackend(int[][] scripts, int[] initialKv) {
            this.scripts = scripts;
            this.kvState = initialKv.clone();
            this.rngState = new int[scripts.length];
        }

        @Override
        public int[] submitStep(boolean[] activeMask, int[] kvPositions, int[] rngPositions) {
            int[] out = new int[scripts.length];
            for (int i = 0; i < scripts.length; i++) {
                if (!activeMask[i]) continue;
                int stepIdx = rngPositions[i];
                int[] script = scripts[i];
                out[i] = stepIdx < script.length ? script[stepIdx] : 999;
                kvState[i] = kvPositions[i] + 1;
                rngState[i] = rngPositions[i] + 1;
            }
            return out;
        }

        @Override
        public void rollbackLane(int lane, int targetKvPos, int targetRngPos) {
            rollbackCalls++;
            kvState[lane] = targetKvPos;
            rngState[lane] = targetRngPos;
        }
    }

    @Test
    @DisplayName("Pipelined decode depths 2 and 4 match synchronous depth-1 tokens and KV/RNG state identically")
    void pipelinedDecodeMatchesSynchronousAcrossDepths() {
        final int STOP = 2;
        int[][] scripts = new int[][]{
                {10, 11, STOP, 99, 100},     // Lane 0 hits STOP at token 3
                {20, 21, 22, 23, 24, 25},    // Lane 1 hits maxTokens=4
                {30, STOP, 32, 33}           // Lane 2 hits STOP at token 2
        };
        LaneSpec[] specs = new LaneSpec[]{
                new LaneSpec(1, 5, 5, 8, STOP, 101L),
                new LaneSpec(1, 3, 3, 4, STOP, 202L),
                new LaneSpec(1, 7, 7, 8, STOP, 303L)
        };
        int[] initKv = new int[]{5, 3, 7};

        // Depth 1: synchronous baseline
        DeterministicScriptBackend syncBackend = new DeterministicScriptBackend(scripts, initKv);
        PipelinedDecodeFeedbackController syncCtrl = new PipelinedDecodeFeedbackController(specs, 1);
        List<CommittedToken> syncTokens = syncCtrl.runToCompletion(syncBackend);
        assertEquals(0, syncBackend.rollbackCalls);

        // Depths 2 and 4: pipelined with lagged feedback and deterministic overrun rollback
        for (int depth : new int[]{2, 4}) {
            DeterministicScriptBackend pipeBackend = new DeterministicScriptBackend(scripts, initKv);
            PipelinedDecodeFeedbackController pipeCtrl = new PipelinedDecodeFeedbackController(specs, depth);
            List<CommittedToken> pipeTokens = pipeCtrl.runToCompletion(pipeBackend);

            // Per-lane token streams must be bit-identical to synchronous decode
            for (int lane = 0; lane < specs.length; lane++) {
                List<Integer> expectedLane = tokensForLane(syncTokens, lane);
                List<Integer> actualLane = tokensForLane(pipeTokens, lane);
                assertEquals(expectedLane, actualLane, "Lane " + lane + " diverged at depth " + depth);
                assertEquals(syncCtrl.getLaneState(lane).getKvPos(),
                        pipeCtrl.getLaneState(lane).getKvPos(), "KV pos diverged at depth " + depth);
                assertEquals(syncCtrl.getLaneState(lane).getRngPos(),
                        pipeCtrl.getLaneState(lane).getRngPos(), "RNG pos diverged at depth " + depth);
                assertEquals(syncBackend.kvState[lane], pipeBackend.kvState[lane],
                        "Backend KV rollback state diverged at depth " + depth);
                assertEquals(syncBackend.rngState[lane], pipeBackend.rngState[lane],
                        "Backend RNG rollback state diverged at depth " + depth);
            }
            assertTrue(pipeCtrl.getStats().getOverrunRollbacks() > 0,
                    "Expected overrun rollback to trigger at depth " + depth);
            assertTrue(pipeBackend.rollbackCalls > 0);
        }
    }

    private static List<Integer> tokensForLane(List<CommittedToken> tokens, int lane) {
        List<Integer> out = new ArrayList<>();
        for (CommittedToken t : tokens) {
            if (t.getLane() == lane) out.add(t.getToken());
        }
        return out;
    }

    // ──────────────────────────────────────────────────────────────────────────
    // ExpertResidencyCache (MoE Fluid Subgraph Residency)
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("ExpertResidencyCache protects whole-window union, enforces CLOCK eviction, and supports bounded prefetch")
    void expertResidencyWholeWindowClockAndPrefetch() {
        ExpertResidencyCache cache = new ExpertResidencyCache(4, 1024L * 1024L);
        Map<Integer, Long> physicalSlots = new HashMap<>();
        AtomicInteger loads = new AtomicInteger(0);

        long e0 = ExpertResidencyCache.expertKey(0, 0);
        long e1 = ExpertResidencyCache.expertKey(0, 1);
        long e2 = ExpertResidencyCache.expertKey(0, 2);
        long e3 = ExpertResidencyCache.expertKey(0, 3);
        long e4 = ExpertResidencyCache.expertKey(0, 4);
        long e5 = ExpertResidencyCache.expertKey(1, 0);

        // Fill all 4 slots
        try (WindowLease lease = cache.acquireWindow(new long[]{e0, e1, e2, e3}, (k, slot) -> {
            physicalSlots.put(slot, k);
            loads.incrementAndGet();
            return true;
        })) {
            assertEquals(0, lease.getHits());
            assertEquals(4, lease.getMisses());
            // While all 4 slots are leased, speculative prefetch must yield (0 loaded)
            int prefetchedUnderLease = cache.prefetchForecast(new long[]{e5}, 1, (k, slot) -> true);
            assertEquals(0, prefetchedUnderLease);
        }

        // Whole-window union protection: request miss e4 followed by hit e0.
        // Pass 1 must lease e0 BEFORE selecting a CLOCK victim for e4, so e0 stays resident!
        int e0SlotBefore = cache.lookupSlot(e0);
        try (WindowLease lease = cache.acquireWindow(new long[]{e4, e0}, (k, slot) -> {
            physicalSlots.put(slot, k);
            loads.incrementAndGet();
            return true;
        })) {
            assertEquals(1, lease.getHits());
            assertEquals(1, lease.getMisses());
            assertEquals(e0SlotBefore, lease.slotForExpert(e0), "Existing hit in union must not be evicted");
            assertTrue(lease.slotForExpert(e4) >= 0);
            assertEquals(e4, physicalSlots.get(lease.slotForExpert(e4)));
        }

        // Failed load must leave map entry unpublished and release partial leases cleanly.
        long eFail = ExpertResidencyCache.expertKey(2, 9);
        assertThrows(RuntimeException.class, () ->
                cache.acquireWindow(new long[]{e0, eFail}, (k, slot) -> k != eFail));
        assertFalse(cache.isResident(eFail));

        // After leases are released, speculative prefetch loads e5 into an unleased slot
        int prefetched = cache.prefetchForecast(new long[]{e5}, 1, (k, slot) -> {
            physicalSlots.put(slot, k);
            return true;
        });
        assertEquals(1, prefetched);
        assertTrue(cache.isResident(e5));

        // Demanding e5 now registers as a prefetch hit!
        try (WindowLease lease = cache.acquireWindow(new long[]{e5}, (k, slot) -> true)) {
            assertEquals(1, lease.getHits());
            assertEquals(0, lease.getMisses());
        }

        LocalityReport report = cache.localityReport();
        assertEquals(4, report.getCapacitySlots());
        assertEquals(1L, report.getPrefetchHits());
        assertEquals(1L, report.getPrefetchLoads());
        assertFalse(report.isUnionFitsBudget()); // 6 unique experts observed > 4 slots
    }

    // ──────────────────────────────────────────────────────────────────────────
    // AutoFitAdmissionPlanner
    // ──────────────────────────────────────────────────────────────────────────

    @Test
    @DisplayName("AutoFitAdmissionPlanner fits largest tuple, preserves explicit overrides, and fails closed on unpriced/OOM")
    void autoFitAdmissionPlannerContracts() {
        long GiB = 1024L * 1024L * 1024L;
        CostProfile profile = new CostProfile(
                "qwen-7b-q4",
                4L * GiB,          // weights
                256L * 1024L,      // 256 KiB per token per stream KV
                64L * 1024L * 1024L, // 64 MiB recurrent state per stream
                512L * 1024L * 1024L, // 512 MiB execution scratch
                1L * GiB,          // 1 GiB runtime reserve
                null);

        // On a 12 GiB GPU: picks largest fitting (context, streams) and fills up to 1 GiB prompt cache.
        FitRequest req = new FitRequest(
                12L * GiB, null, null, null,
                new int[]{32768, 8192, 4096}, new int[]{4, 2, 1}, 1L * GiB);
        AdmissionReceipt ok = AutoFitAdmissionPlanner.plan(profile, req);
        assertTrue(ok.isAdmitted());
        assertTrue(ok.getTotalRequiredBytes() <= 12L * GiB);
        assertTrue(ok.getHeadroomBytes() >= 0L);

        // Explicit overrides (including 0 context / 0 prompt cache) are preserved verbatim.
        FitRequest fixedZero = new FitRequest(8L * GiB, 0, 1, 0L, null, null, 1L * GiB);
        AdmissionReceipt zeroReceipt = AutoFitAdmissionPlanner.plan(profile, fixedZero);
        assertTrue(zeroReceipt.isAdmitted());
        assertEquals(0, zeroReceipt.getContextTokens());
        assertEquals(1, zeroReceipt.getParallelStreams());
        assertEquals(0L, zeroReceipt.getPromptCacheBytes());

        // Unpriced component refuses by name.
        CostProfile unpriced = new CostProfile("mystery-vlm", 4L * GiB, 0L, 0L, 0L, 0L, "vision_tower_scratch");
        AdmissionReceipt refUnpriced = AutoFitAdmissionPlanner.plan(unpriced, req);
        assertFalse(refUnpriced.isAdmitted());
        assertEquals("unpriced_component:vision_tower_scratch", refUnpriced.getRefusalReason());

        // Unknown device capacity (<= 0) fails closed.
        AdmissionReceipt refUnknown = AutoFitAdmissionPlanner.plan(profile,
                new FitRequest(0L, 4096, 1, 0L, null, null, 0L));
        assertFalse(refUnknown.isAdmitted());
        assertEquals("unknown_device_capacity", refUnknown.getRefusalReason());

        // Impossible memory budget refuses by model name without shrinking fixed overrides.
        AdmissionReceipt refOom = AutoFitAdmissionPlanner.plan(profile,
                new FitRequest(2L * GiB, 4096, 1, 0L, null, null, 0L));
        assertFalse(refOom.isAdmitted());
        assertEquals("insufficient_device_memory_for_qwen-7b-q4", refOom.getRefusalReason());
    }

    @Test
    @DisplayName("DynamicShapePlanExecutor exposes ADR-0103 ExecutionModeAuction backed by its ledger")
    void executorExposesExecutionModeAuction() {
        try (SameDiff sd = SameDiff.create();
             ArrayCacheMemoryMgr mmgr = new ArrayCacheMemoryMgr();
             DynamicShapePlanExecutor exec = new DynamicShapePlanExecutor(sd, mmgr)) {
            assertNotNull(exec.getExecutionModeLedger());
            assertNotNull(exec.getExecutionModeAuction());
            assertEquals(exec.getExecutionModeLedger(), exec.getExecutionModeAuction().getLedger());
        }
    }
}
