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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bytedeco.javacpp.Pointer;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Proves the three independent per-op routing levels from ADR-0167: a rule set through
 * {@link Environment#setOpHelperPriority(String)} (eager, {@code nd4j.helpers.opPriority}),
 * {@link Environment#setDspOpBackendPriority(String)} (DSP graph lane,
 * {@code nd4j.dsp.opBackendPriority}), or {@link Environment#setDspOpLaneRoute(String)} (in-lane,
 * {@code nd4j.dsp.opLaneRoute}) is exclusive, is visible in each level's own receipt
 * ({@link HelperEngineTiming} for eager, the per-segment compilation audit's
 * {@code routingPolicyRule} field for the graph lane, the KernelSpec census's
 * {@code routePolicy} cell field for in-lane), fails closed naming the rule when none of its
 * choices can realize the op, and throws at set time on an unknown or malformed rule. Every test
 * targets {@code -Dbackend.artifactId=nd4j-native} (the CPU artifact ADR-0167 asks this class to
 * cover); the mechanisms themselves are backend-agnostic (same {@code sd::config::RoutingPolicy}
 * on every artifact), so this is deliberately mechanism coverage, not a cross-backend parity
 * sweep.
 */
@Isolated("Toggles the process-wide per-op routing policy and op timing")
public class AdrPerOpRoutingPolicyTest {

    private String previousOpHelperPriority;
    private String previousDspOpBackendPriority;
    private String previousDspOpLaneRoute;
    private String previousDisabled;
    private String previousHelperPriority;
    private boolean previousAllowed;

    private void snapshot() {
        Environment env = Nd4j.getEnvironment();
        previousOpHelperPriority = env.opHelperPriority();
        previousDspOpBackendPriority = env.dspOpBackendPriority();
        previousDspOpLaneRoute = env.dspOpLaneRoute();
        previousDisabled = env.disabledHelperEngines();
        previousHelperPriority = env.helperEnginePriority();
        previousAllowed = env.helpersAllowed();
    }

    @AfterEach
    void restore() {
        Environment env = Nd4j.getEnvironment();
        if (previousOpHelperPriority != null) env.setOpHelperPriority(previousOpHelperPriority);
        if (previousDspOpBackendPriority != null) env.setDspOpBackendPriority(previousDspOpBackendPriority);
        if (previousDspOpLaneRoute != null) env.setDspOpLaneRoute(previousDspOpLaneRoute);
        if (previousDisabled != null) env.setDisabledHelperEngines(previousDisabled);
        if (previousHelperPriority != null) env.setHelperEnginePriority(previousHelperPriority);
        env.allowHelpers(previousAllowed);
    }

    private static void runMatmulSweep() {
        INDArray a = Nd4j.rand(DataType.FLOAT, 8, 8);
        INDArray b = Nd4j.rand(DataType.FLOAT, 8, 8);
        Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b).addIntegerArguments(0, 0, 0, 0).build());
    }

    // ------------------------------------------------------------------
    // Unknown/malformed rule text throws at set time, for every level.
    // ------------------------------------------------------------------

    @Test
    void unknownEagerOpPriorityChoiceThrowsAndNamesCompiledInEngines() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        String compiledIn = env.compiledInHelperEngines();
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> env.setOpHelperPriority("declarable/matmul=not_a_real_helper_engine_xyz"));
        String message = thrown.getMessage() == null ? "" : thrown.getMessage();
        for (String engine : compiledIn.split(",")) {
            assertTrue(message.contains(engine),
                    "unknown eager-choice error should name compiled-in engine '" + engine + "': " + message);
        }
    }

    @Test
    void unknownDspBackendPriorityChoiceThrows() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> env.setDspOpBackendPriority("declarable/matmul=not_a_real_graph_backend_xyz"));
        String message = thrown.getMessage() == null ? "" : thrown.getMessage();
        assertTrue(message.contains("not_a_real_graph_backend_xyz"),
                "error should name the rejected choice: " + message);
    }

    @Test
    void unknownDspLaneRouteChoiceThrows() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> env.setDspOpLaneRoute("declarable/add=not_a_real_route_xyz"));
        String message = thrown.getMessage() == null ? "" : thrown.getMessage();
        assertTrue(message.contains("not_a_real_route_xyz"),
                "error should name the rejected choice: " + message);
    }

    @Test
    void malformedRuleTextThrowsAtSetTimeForEveryLevel() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        // No '=' at all.
        assertThrows(RuntimeException.class, () -> env.setOpHelperPriority("declarable/matmul"));
        // Empty op key.
        assertThrows(RuntimeException.class, () -> env.setDspOpBackendPriority("=native"));
        // Empty choice list.
        assertThrows(RuntimeException.class, () -> env.setDspOpLaneRoute("declarable/add="));
    }

    // ------------------------------------------------------------------
    // No rule -> today's behaviour, unchanged.
    // ------------------------------------------------------------------

    @Test
    void noRuleLeavesEagerDispatchUnchanged() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setOpHelperPriority("");
        assertEquals("", env.opHelperPriority());
        env.setDspOpBackendPriority("");
        assertEquals("", env.dspOpBackendPriority());
        env.setDspOpLaneRoute("");
        assertEquals("", env.dspOpLaneRoute());
        // The mechanism must not break ordinary execution when no rule is configured.
        runMatmulSweep();
    }

    // ------------------------------------------------------------------
    // Level 1 (eager): pin matmul to each compiled-in helper engine (falling back to
    // native only if that engine cannot realize this exact call) and assert, from
    // HelperEngineTiming's receipt, that no OTHER compiled-in engine ever ran matmul
    // while the pin was active.
    // ------------------------------------------------------------------

    @Test
    void pinningMatmulToEachCompiledInHelperEngineRestrictsItToThatEngineOrNative() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.allowHelpers(true);
        env.setDisabledHelperEngines("");
        env.setHelperEnginePriority("");
        String compiledIn = env.compiledInHelperEngines();
        assertFalse(compiledIn.isEmpty());

        for (String engine : compiledIn.split(",")) {
            String timingName = timingSpelling(engine);
            // ",native" so an engine that genuinely cannot realize this call falls back to
            // native instead of failing closed -- this test is about exclusivity (no OTHER
            // engine ever runs), not about forcing every engine to be deliverable here.
            String rule = "declarable/matmul=" + engine + ",native";
            env.setOpHelperPriority(rule);
            assertEquals(rule, env.opHelperPriority());

            HelperEngineTiming.capture("pin-" + engine, AdrPerOpRoutingPolicyTest::runMatmulSweep).forEach(row -> {
                for (String other : compiledIn.split(",")) {
                    if (other.equals(engine)) continue;
                    assertFalse(row.ranOn(timingSpelling(other)),
                            "engine '" + other + "' must not run matmul while pinned to '" + engine
                                    + "' (rule '" + rule + "'): " + row);
                }
            });

            env.setOpHelperPriority("");
        }
    }

    /** canonical CoreConfig engine name -> HelperEngineTiming's samediff::getEngineName spelling. */
    private static String timingSpelling(String canonicalName) {
        switch (canonicalName) {
            case "cpu": return HelperEngineTiming.CPU;
            case "cuda": return HelperEngineTiming.CUDA;
            case "onednn": return HelperEngineTiming.ONEDNN;
            case "arm": return HelperEngineTiming.ARM;
            case "accelerate": return HelperEngineTiming.ACCELERATE;
            case "mps": return HelperEngineTiming.MPS;
            case "mlir": return HelperEngineTiming.MLIR;
            case "vulkan": return HelperEngineTiming.VULKAN;
            default: throw new IllegalArgumentException("No HelperEngineTiming spelling for '" + canonicalName + "'");
        }
    }

    /**
     * Fail-closed: a rule whose only choice cannot realize the call must throw naming the rule,
     * never silently fall back to native or to a different engine. No BLAS/oneDNN/ARM/Accelerate/
     * MPS vendor matmul kernel supports INT64 operands (those libraries are floating-point only),
     * so pinning matmul to a single compiled-in vendor engine for an INT64 call is undeliverable
     * by construction, regardless of which engine this artifact happens to compile in.
     */
    @Test
    void eagerFailClosedWhenPinnedChoiceCannotRealizeTheOp() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.allowHelpers(true);
        String compiledIn = env.compiledInHelperEngines();
        String vendorEngine = null;
        for (String engine : compiledIn.split(",")) {
            if (!"cpu".equals(engine) && !"cuda".equals(engine)) { vendorEngine = engine; break; }
        }
        // An artifact that compiled in no vendor helper (own-engine only) has no engine that could
        // ever be "the wrong engine" for this call, so the fail-closed path under test cannot be
        // exercised: report that as an explicit skip naming the build's engines, never a silent pass.
        Assumptions.assumeTrue(vendorEngine != null,
                "no vendor helper engine compiled into this artifact; compiledInHelperEngines()='" + compiledIn
                        + "' holds only own-engine entries, so the eager fail-closed path is not exercisable here");
        // 'I64' is the routing policy's dtype token (OpIdentityKey dtypeToken); 'INT64' is the
        // DataType enum name and would never match a rule, which would make this test vacuous.
        String rule = "declarable/matmul:I64=" + vendorEngine;
        env.setOpHelperPriority(rule);

        INDArray a = Nd4j.create(DataType.INT64, 4, 4);
        INDArray b = Nd4j.create(DataType.INT64, 4, 4);
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b)
                        .addIntegerArguments(0, 0, 0, 0).build()));
        String message = causeChainMessages(thrown);
        assertTrue(message.contains(rule),
                "eager fail-closed error must name the rule '" + rule + "': " + message);
    }

    /** All messages of {@code thrown} and its causes, so a wrapper exception cannot hide the rule text. */
    private static String causeChainMessages(Throwable thrown) {
        StringBuilder messages = new StringBuilder();
        for (Throwable t = thrown; t != null; t = t.getCause()) {
            if (t.getMessage() != null) messages.append(t.getMessage()).append(" | ");
        }
        return messages.toString();
    }

    // ------------------------------------------------------------------
    // ADR-0167 ordering at the eager level: "native" always realizes the op, so every
    // choice listed AFTER it is unreachable and the walk must stop there (the graph
    // lane's applyGraphLaneRoutingPolicy already does; ADR-0168 1.4 requires the same
    // at every level). Before the fix this walk kept going past native and admitted
    // the first eligible engine listed after it, so a "declarable/matmul=native,onednn"
    // rule silently ran oneDNN. HelperEngineTiming's receipt is the proof: a call the
    // native body realized records no engine at all (helperPct == 0).
    // ------------------------------------------------------------------

    @Test
    void nativeChoiceStopsTheEagerWalkAndChoicesListedAfterItNeverRun() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.allowHelpers(true);
        env.setDisabledHelperEngines("");
        env.setHelperEnginePriority("");
        String compiledIn = env.compiledInHelperEngines();
        assertFalse(compiledIn.isEmpty());

        // Native listed FIRST, then every compiled-in engine: none of the engines may run
        // the op. On a CPU artifact with oneDNN compiled in this is exactly the rule that
        // regressed: the FLOAT32 sweep used to land on oneDNN instead of the native body.
        StringBuilder rule = new StringBuilder("declarable/matmul=native");
        for (String engine : compiledIn.split(",")) rule.append(',').append(engine.trim());
        env.setOpHelperPriority(rule.toString());
        assertEquals(rule.toString(), env.opHelperPriority());

        HelperEngineTiming.Row row = HelperEngineTiming.observe("matmul", AdrPerOpRoutingPolicyTest::runMatmulSweep);
        assertFalse(row.helperRan(),
                "no helper engine may run matmul when the rule lists native first (choices after native "
                        + "are unreachable by ADR-0167 ordering); rule '" + rule + "' produced: " + row);
        env.setOpHelperPriority("");
    }

    /**
     * The other half of the ordering contract: engines listed BEFORE {@code native} stay
     * candidates, and {@code native} stays the floor. A rule naming an engine that cannot
     * realize this exact call followed by {@code native} must skip the engine and run the
     * native body -- never a fail-closed throw (native is listed) and never a different
     * engine. No vendor matmul kernel supports INT64 operands, so the vendor engine is
     * provably skipped and the native body provably ran (exact integer result, and no
     * engine in the timing receipt).
     */
    @Test
    void engineBeforeNativeIsSkippedAndNativeStaysTheFloor() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.allowHelpers(true);
        env.setDisabledHelperEngines("");
        env.setHelperEnginePriority("");
        String compiledIn = env.compiledInHelperEngines();
        String vendorEngine = null;
        for (String engine : compiledIn.split(",")) {
            if (!"cpu".equals(engine) && !"cuda".equals(engine)) { vendorEngine = engine; break; }
        }
        // Same skip rationale as eagerFailClosedWhenPinnedChoiceCannotRealizeTheOp: without a
        // vendor engine there is nothing that could be skipped, so the arm is not exercisable.
        Assumptions.assumeTrue(vendorEngine != null,
                "no vendor helper engine compiled into this artifact; compiledInHelperEngines()='" + compiledIn
                        + "' holds only own-engine entries, so the skip-to-native arm is not exercisable here");
        // 'I64' is the routing policy's dtype token (OpIdentityKey dtypeToken); 'INT64' is the
        // DataType enum name and would never match a rule, which would make this test vacuous.
        String rule = "declarable/matmul:I64=" + vendorEngine + ",native";
        env.setOpHelperPriority(rule);

        INDArray a = Nd4j.create(DataType.INT64, 4, 4);
        INDArray b = Nd4j.create(DataType.INT64, 4, 4);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                a.putScalar(i, j, i * 4 + j + 1);
                b.putScalar(i, j, (i == j) ? 2L : 0L);
            }
        }
        INDArray out = Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b)
                .addIntegerArguments(0, 0, 0, 0).build())[0];
        // The native body realized the call: exact integer result (a x 2I), no throw despite the
        // vendor engine being unable to realize INT64 matmul.
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                long expected = (i * 4 + j + 1) * 2L;
                assertEquals(expected, out.getLong(i, j),
                        "native must realize INT64 matmul when listed after an engine that cannot: cell (" + i + ")"
                                + j);
            }
        }
        HelperEngineTiming.Row row = HelperEngineTiming.observe("matmul", () -> Nd4j.exec(DynamicCustomOp
                .builder("matmul").addInputs(a, b).addIntegerArguments(0, 0, 0, 0).build()));
        assertFalse(row.helperRan(),
                "no engine may replace the native body under rule '" + rule + "': " + row);
        env.setOpHelperPriority("");
    }

    // ------------------------------------------------------------------
    // Level 2 (DSP graph lane): the per-segment compilation audit's routingPolicyRule field is
    // the receipt. "DEFAULT" with no rule, the rule text with one active, "DEFAULT" again after
    // clearing.
    // ------------------------------------------------------------------

    @Test
    void dspGraphLaneRoutingPolicyReceiptAppearsInSegmentCompilationAudit() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("");

        // The artifact's own list of compiled-in graph backends (CoreConfig::compiledInGraphBackends,
        // the same list the rule validator accepts), so this needs no build-specific knowledge and
        // no parsing of an error message.
        String compiledIn = env.compiledInGraphBackends();
        Assumptions.assumeTrue(!compiledIn.isEmpty(),
                "no graph backend compiled into this artifact (compiledInGraphBackends() is empty); the "
                        + "graph-lane receipt is exercised only with a listed backend");
        // A one-op matmul graph is a single-member host-lane range, which ADR-0142's profitability
        // floor declines for every host backend unless the pin sets capabilityOnly. The receipt this
        // test checks is written at COMPILE time, so the plan must compile under the rule: pick a
        // backend that admits a one-op matmul range when pinned (probe: pin each candidate, fresh
        // SameDiff per probe, execution must succeed) instead of assuming the first listed name can.
        String backend = firstBackendAdmittingSingleOpMatmul(compiledIn);
        Assumptions.assumeTrue(backend != null,
                "no compiled-in graph backend (" + compiledIn + ") admits a pinned one-op matmul range "
                        + "in this build; the compile-time receipt is not exercisable");

        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, 4, 4);
        SDVariable weight = sd.constant("weight", Nd4j.rand(DataType.FLOAT, 4, 4));
        sd.mmul("out", input, weight);
        Map<String, INDArray> inputs = Map.of("input", Nd4j.rand(DataType.FLOAT, 4, 4));

        try {
            // The DEFAULT receipt needs its own plan compiled with no rule; a plan compiled under a
            // rule keeps that rule in its audit forever (a compile-time artifact), so reuse would
            // re-admit the SEALED segment instead of compiling under the new policy.
            sd.output(inputs, "out");
            assertEquals("DEFAULT", segmentRoutingPolicyRule(sd, 0),
                    "no rule configured -> segment receipt must read DEFAULT");
            sd.close();

            sd = SameDiff.create();
            SDVariable in2 = sd.placeHolder("input", DataType.FLOAT, 4, 4);
            SDVariable w2 = sd.constant("weight", Nd4j.rand(DataType.FLOAT, 4, 4));
            sd.mmul("out", in2, w2);
            Map<String, INDArray> inputs2 = Map.of("input", Nd4j.rand(DataType.FLOAT, 4, 4));
            // ",native" keeps native a legitimate choice, so this stays a receipt-only test: it asserts
            // the rule text reaches the segment audit, not that the backend can realize matmul here.
            String rule = "declarable/matmul=" + backend + ",native";
            env.setDspOpBackendPriority(rule);

            sd.output(inputs2, "out");
            assertEquals(rule, segmentRoutingPolicyRule(sd, 0),
                    "pinned rule must appear verbatim in the segment's own receipt");
        } finally {
            sd.close();
        }
    }

    /**
     * The first listed backend whose PIN admits a one-op matmul SameDiff graph (execution succeeds).
     * Each candidate is probed with a fresh SameDiff under rule {@code declarable/matmul=<b>,native}
     * so no probe sees another's sealed plan. Null when none admits (the caller must skip).
     */
    private static String firstBackendAdmittingSingleOpMatmul(String compiledIn) {
        Environment env = Nd4j.getEnvironment();
        for (String candidate : compiledIn.split(",")) {
            candidate = candidate.trim();
            if (candidate.isEmpty()) continue;
            String rule = "declarable/matmul=" + candidate + ",native";
            env.setDspOpBackendPriority(rule);
            SameDiff sd = SameDiff.create();
            try {
                SDVariable input = sd.placeHolder("input", DataType.FLOAT, 4, 4);
                SDVariable weight = sd.constant("weight", Nd4j.rand(DataType.FLOAT, 4, 4));
                sd.mmul("out", input, weight);
                sd.output(Map.of("input", Nd4j.rand(DataType.FLOAT, 4, 4)), "out");
                // Clear BEFORE returning: the compilation audit is a compile-time artifact, so any
                // plan compiled while the rule is active carries the rule text in its receipt. The
                // caller's DEFAULT-receipt plan must compile with no rule configured.
                env.setDspOpBackendPriority("");
                return candidate;
            } catch (RuntimeException probeFailure) {
                // This backend declines the pinned one-op range; try the next.
            } finally {
                sd.close();
            }
        }
        env.setDspOpBackendPriority("");
        return null;
    }

    /**
     * Fail-closed at the DSP graph lane (ADR-0167 "Fail-closed"): a {@code nd4j.dsp.opBackendPriority}
     * rule that excludes {@code native} and names a graph backend that cannot realize the slot must
     * make the plan fail at compile/admission time with an error naming the rule, never run the op on
     * the native slot path. The unrealizable (backend, dtype) pair is found dynamically: every
     * compiled-in graph backend is probed with {@code add} over a set of dtypes, so the test needs no
     * build-specific knowledge of which lowering declines which dtype. Each probe must either succeed
     * (the backend realized it) or throw naming the rule; any other failure is a contract violation.
     * For every pair that failed closed, the same rule with {@code ,native} appended must succeed and
     * produce the correct sum, proving native stays a legitimate choice when it is listed.
     */
    @Test
    void dspGraphLaneFailsClosedWhenPinnedBackendCannotRealizeTheOp() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("");
        String compiledIn = env.compiledInGraphBackends();
        Assumptions.assumeTrue(!compiledIn.isEmpty(),
                "no graph backend compiled into this artifact (compiledInGraphBackends() is empty); "
                        + "there is no backend to pin an op to");

        // routing-policy dtype token (OpIdentityKey dtypeToken) -> DataType
        Map<String, DataType> probes = new LinkedHashMap<>();
        probes.put("F32", DataType.FLOAT);
        probes.put("F64", DataType.DOUBLE);
        probes.put("F16", DataType.HALF);
        probes.put("BF16", DataType.BFLOAT16);
        probes.put("I32", DataType.INT32);
        probes.put("I64", DataType.INT64);
        probes.put("I16", DataType.INT16);
        probes.put("I8", DataType.INT8);
        probes.put("U8", DataType.UINT8);

        List<String> failedClosed = new ArrayList<>();
        List<String> realized = new ArrayList<>();
        for (String backend : compiledIn.split(",")) {
            backend = backend.trim();
            for (Map.Entry<String, DataType> probe : probes.entrySet()) {
                String rule = "declarable/add:" + probe.getKey() + "=" + backend;
                env.setDspOpBackendPriority(rule);
                Throwable failure = runPinnedAdd(probe.getValue(), null);
                if (failure == null) {
                    realized.add(rule);
                    continue;
                }
                String messages = causeChainMessages(failure);
                assertTrue(messages.contains(rule),
                        "a pinned graph-lane rule that cannot be realized must fail naming the rule '" + rule
                                + "', not with an unrelated error: " + messages);
                assertTrue(messages.contains(backend),
                        "the failure must name the pinned backend '" + backend + "' and its rejection: " + messages);
                failedClosed.add(rule);

                // Same pin with native listed last: native is a legitimate choice, so it must run.
                String withNative = rule + ",native";
                env.setDspOpBackendPriority(withNative);
                Throwable nativeFailure = runPinnedAdd(probe.getValue(), Boolean.TRUE);
                assertNull(nativeFailure,
                        "rule '" + withNative + "' lists native, so the op must execute: " + nativeFailure);
            }
        }
        env.setDspOpBackendPriority("");
        Assumptions.assumeTrue(!failedClosed.isEmpty(),
                "every compiled-in graph backend (" + compiledIn + ") realized add for every probed dtype "
                        + realized + "; no unrealizable pin exists in this build to exercise fail-closed");
    }

    /**
     * Builds a one-op {@code add} graph of {@code type} and executes it under the currently active
     * rule. Returns the failure, or {@code null} on success; when {@code verifySum} is set the result
     * is also checked against the expected sum.
     */
    private static Throwable runPinnedAdd(DataType type, Boolean verifySum) {
        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", type, 4, 4);
            SDVariable y = sd.placeHolder("y", type, 4, 4);
            x.add("sum", y);
            INDArray xs = Nd4j.ones(type, 4, 4);
            INDArray ys = Nd4j.ones(type, 4, 4).addi(1);
            Map<String, INDArray> out = sd.output(Map.of("x", xs, "y", ys), "sum");
            if (verifySum != null && verifySum) {
                INDArray expected = Nd4j.ones(type, 4, 4).addi(2);
                assertEquals(expected.castTo(DataType.DOUBLE), out.get("sum").castTo(DataType.DOUBLE),
                        "pinned add produced a wrong sum for " + type);
            }
            return null;
        } catch (AssertionError e) {
            throw e;
        } catch (Throwable t) {
            return t;
        } finally {
            sd.close();
        }
    }

    /**
     * The {@code <lane>/mapped|translated} qualifier is validated against the lane registry, not a
     * hand-written list: every lane the validator reports as registered must be accepted, and an
     * unregistered lane must be rejected naming the registered ones.
     */
    @Test
    void laneRouteQualifierIsValidatedAgainstTheLaneRegistry() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> env.setDspOpLaneRoute("declarable/add=not_a_registered_lane_xyz/mapped"));
        String message = thrown.getMessage() == null ? "" : thrown.getMessage();
        String marker = "registered lane (";
        int markerAt = message.indexOf(marker);
        int open = markerAt < 0 ? -1 : markerAt + marker.length() - 1;
        int close = open < 0 ? -1 : message.indexOf(')', open);
        assertTrue(open >= 0 && close > open,
                "expected '" + marker + "lane1,lane2,...)' in the unknown-lane error: " + message);
        String lanes = message.substring(open + 1, close).trim();
        Assumptions.assumeTrue(!lanes.isEmpty(),
                "the lane registry reports no registered lane in this build; nothing to qualify: " + message);
        for (String lane : lanes.split(",")) {
            String rule = "declarable/add=" + lane.trim() + "/translated";
            env.setDspOpLaneRoute(rule);
            assertEquals(rule, env.dspOpLaneRoute(), "registered lane '" + lane + "' must be accepted");
        }
        env.setDspOpLaneRoute("");
    }

    private static String segmentRoutingPolicyRule(SameDiff sd, int segIdx) {
        Pointer handle = DspPlanAssertions.getPlanHandleForQuery(sd);
        int segmentCount = Nd4j.getNativeOps().getPlanNumSegments(handle);
        assertTrue(segmentCount >= 1,
                "the plan has " + segmentCount + " segments; the compilation audit receipt needs at least one "
                        + "(the one-op matmul graph must compile to a segment)");
        assertTrue(segIdx < segmentCount, "segment " + segIdx + " requested but the plan has only " + segmentCount);
        String auditJson = Nd4j.getNativeOps().getPlanSegmentCompilationAudit(handle, segIdx);
        JsonObject audit = new JsonParser().parse(auditJson).getAsJsonObject();
        assertTrue(audit.has("routingPolicyRule"), "compilation audit missing routingPolicyRule: " + auditJson);
        return audit.get("routingPolicyRule").getAsString();
    }

    // ------------------------------------------------------------------
    // Level 3 (in-lane): the KernelSpec census's per-cell routePolicy field is the receipt.
    // "mapped"/"translated" are always valid choices (no compiled-in dependency), so this test
    // needs no backend-specific discovery.
    // ------------------------------------------------------------------

    @Test
    void dspOpLaneRouteReceiptAppearsInCensusRoutePolicy() throws IOException {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpLaneRoute("");
        assertEquals("DEFAULT", censusRoutePolicyForAdd(), "no rule configured -> census cell must read DEFAULT");

        String rule = "declarable/add=translated";
        env.setDspOpLaneRoute(rule);
        assertEquals(rule, censusRoutePolicyForAdd(),
                "pinned in-lane rule must appear verbatim in the census cell's routePolicy");

        env.setDspOpLaneRoute("");
        assertEquals("DEFAULT", censusRoutePolicyForAdd(), "clearing the rule must restore the DEFAULT receipt");
    }

    /**
     * The first row-census cell whose identity is {@code declarable/add}, regardless of lane/dtype
     * (every cell for that identity resolves the same op-level rule, since this rule has no
     * {@code :dtype} or {@code @device} qualifier).
     */
    private static String censusRoutePolicyForAdd() throws IOException {
        return censusRoutePolicyFor("add", "declarable/add");
    }

    /** The first row-scoped census cell of {@code rowName} whose identity is {@code identity}, and its routePolicy. */
    private static String censusRoutePolicyFor(String rowName, String identity) throws IOException {
        String json = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(rowName);
        assertTrue(json != null && !json.isEmpty(),
                "kernelSpecRowCoverageCensusReport(" + rowName + ") returned empty output");
        ObjectMapper mapper = new ObjectMapper();
        JsonNode document = mapper.readTree(json);
        assertFalse(document.has("error"),
                "kernelSpecRowCoverageCensusReport(" + rowName + ") returned error: " + json);
        JsonNode coverage = document.path("coverage");
        assertTrue(coverage.isArray() && coverage.size() > 0,
                "kernelSpecRowCoverageCensusReport(" + rowName + ") returned no coverage cells");
        for (JsonNode cell : coverage) {
            if (identity.equals(cell.path("identity").asText())) {
                assertTrue(cell.has("routePolicy"), "cell missing routePolicy: " + cell);
                return cell.path("routePolicy").asText();
            }
        }
        throw new AssertionError("no census cell found for row '" + rowName + "' identity '" + identity + "'");
    }

    // ------------------------------------------------------------------
    // Legacy-family identities: legacy/<FAMILY>/<opNumber> addresses a native legacy entry point
    // (here TRANSFORM_SAME op 0 = Abs, loops/legacy_ops.h) at the graph-lane and in-lane levels.
    // ------------------------------------------------------------------

    /**
     * A legacy identity rule is accepted at the graph-lane and in-lane levels, appears in the in-lane
     * census receipt of that exact legacy identity, and routes a legacy op in a DSP graph: the Abs
     * slot's segment carries the rule in its compilation audit, and the result is still correct with
     * the rule active (the rule lists {@code native}, so native stays a legitimate choice).
     */
    @Test
    void legacyIdentityRuleParsesAndAppearsInRoutingReceipts() throws IOException {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("");
        env.setDspOpLaneRoute("");
        String legacyKey = "legacy/TRANSFORM_SAME/0";

        // Level 3: the census cell of the legacy identity itself reports the rule.
        assertEquals("DEFAULT", censusRoutePolicyFor("transform_same/Abs", legacyKey),
                "no rule -> legacy census cell must read DEFAULT");
        String laneRule = legacyKey + "=translated";
        env.setDspOpLaneRoute(laneRule);
        assertEquals(laneRule, env.dspOpLaneRoute());
        assertEquals(laneRule, censusRoutePolicyFor("transform_same/Abs", legacyKey),
                "a legacy identity rule must appear verbatim in the legacy census cell's routePolicy");
        env.setDspOpLaneRoute("");
        assertEquals("DEFAULT", censusRoutePolicyFor("transform_same/Abs", legacyKey), "clearing the rule must restore DEFAULT");

        // Level 2: the legacy slot resolves the rule and still executes correctly.
        String compiledIn = env.compiledInGraphBackends();
        String rule = legacyKey + "=" + (compiledIn.isEmpty() ? "native" : compiledIn.split(",")[0].trim() + ",native");
        env.setDspOpBackendPriority(rule);
        assertEquals(rule, env.dspOpBackendPriority());

        SameDiff sd = SameDiff.create();
        try {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 4);
            sd.math.abs("out", x);
            INDArray negatives = Nd4j.ones(DataType.FLOAT, 4, 4).negi();
            Map<String, INDArray> out = sd.output(Map.of("x", negatives), "out");
            assertEquals(Nd4j.ones(DataType.FLOAT, 4, 4), out.get("out"), "abs under a legacy identity rule");
            if (!compiledIn.isEmpty()) {
                assertEquals(rule, segmentRoutingPolicyRule(sd, 0),
                        "the legacy slot's segment must carry the legacy identity rule in its compilation audit");
            }
        } finally {
            sd.close();
            env.setDspOpBackendPriority("");
        }
    }

    /**
     * An unknown legacy identity is a parse error at every level (never a rule that silently matches
     * nothing), the error names the offending key, and the previously active rules are left untouched.
     * At the eager level a legacy key is also rejected when its family has no eager helper hook
     * (PAIRWISE: the native executioner calls a helper hook for the transform families and REDUCE3
     * only), because nothing could honor the rule.
     */
    @Test
    void unknownLegacyIdentityKeyIsRejectedAndLeavesRulesUnchanged() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("declarable/matmul=native");
        env.setDspOpLaneRoute("declarable/add=translated");

        String[] unknownKeys = {
                "legacy/TRANSFORM_SAME/999999",
                "legacy/NOT_A_FAMILY/0",
                "legacy/TRANSFORM_SAME",
                "legacy/"
        };
        for (String key : unknownKeys) {
            RuntimeException graphLane = assertThrows(RuntimeException.class,
                    () -> env.setDspOpBackendPriority(key + "=native"), key);
            assertTrue(causeChainMessages(graphLane).contains(key),
                    "graph-lane error must name the unknown legacy key '" + key + "': " + causeChainMessages(graphLane));
            RuntimeException inLane = assertThrows(RuntimeException.class,
                    () -> env.setDspOpLaneRoute(key + "=translated"), key);
            assertTrue(causeChainMessages(inLane).contains(key),
                    "in-lane error must name the unknown legacy key '" + key + "': " + causeChainMessages(inLane));
        }
        assertEquals("declarable/matmul=native", env.dspOpBackendPriority(),
                "a rejected rule must leave the previous graph-lane rules exactly as they were");
        assertEquals("declarable/add=translated", env.dspOpLaneRoute(),
                "a rejected rule must leave the previous in-lane rules exactly as they were");

        RuntimeException eager = assertThrows(RuntimeException.class,
                () -> env.setOpHelperPriority("legacy/PAIRWISE/0=native"));
        assertTrue(causeChainMessages(eager).contains("legacy/PAIRWISE/0"),
                "eager-level rejection of a legacy family without a helper hook must name the key: "
                        + causeChainMessages(eager));
        for (String key : unknownKeys) {
            RuntimeException unknownEager = assertThrows(RuntimeException.class,
                    () -> env.setOpHelperPriority(key + "=native"), key);
            assertTrue(causeChainMessages(unknownEager).contains(key),
                    "eager error must name the unknown legacy key '" + key + "': " + causeChainMessages(unknownEager));
        }
        env.setDspOpBackendPriority("");
        env.setDspOpLaneRoute("");
    }

    /**
     * The eager level honors a legacy identity rule in the helper hook the native executioner calls
     * for that family (TRANSFORM_SAME op 0 = Abs). A rule that excludes {@code native} fails closed,
     * naming the rule, for a call no legacy helper takes: legacy transform helpers take FLOAT32 and
     * DOUBLE only, so an INT32 call is undeliverable to every engine by construction. The same rule
     * with {@code native} listed runs the native body and returns the native result.
     */
    @Test
    void eagerLegacyRuleFailsClosedAndNativeStaysTheFloor() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.allowHelpers(true);
        String compiledIn = env.compiledInHelperEngines();
        String ownEngine = null;
        for (String engine : compiledIn.split(",")) {
            String name = engine.trim();
            if ("cpu".equals(name) || "cuda".equals(name)) { ownEngine = name; break; }
        }
        // The transform helper hook exists on the CPU and CUDA artifacts only; a device-only artifact
        // refuses an eager legacy rule when it is set, so there is nothing to exercise there.
        Assumptions.assumeTrue(ownEngine != null,
                "no eager legacy helper hook on this artifact; compiledInHelperEngines()='" + compiledIn + "'");

        INDArray negatives = Nd4j.create(DataType.INT32, 4, 4).assign(-3);
        INDArray expected = Nd4j.create(DataType.INT32, 4, 4).assign(3);

        // 'I32' is the routing policy's dtype token; the clause keeps the rule off every other dtype.
        String pinned = "legacy/TRANSFORM_SAME/0:I32=" + ownEngine;
        env.setOpHelperPriority(pinned);
        assertEquals(pinned, env.opHelperPriority());
        RuntimeException thrown = assertThrows(RuntimeException.class, () -> Transforms.abs(negatives));
        assertTrue(causeChainMessages(thrown).contains(pinned),
                "eager legacy fail-closed error must name the rule '" + pinned + "': " + causeChainMessages(thrown));

        String floored = pinned + ",native";
        env.setOpHelperPriority(floored);
        INDArray result = Transforms.abs(negatives);
        env.setOpHelperPriority("");
        assertEquals(expected, result, "abs must run the native body under rule '" + floored + "'");
    }

    /**
     * A rule key is validated at every level by the one function the three lookups are built from: a
     * key that names no registered declarable op and no KernelSpec row is a parse error (never a rule
     * that silently matches nothing), the error names the key, and the previously active rules are
     * left untouched.
     */
    @Test
    void unknownOpKeyIsRejectedAtEveryLevelAndLeavesRulesUnchanged() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setOpHelperPriority("declarable/matmul=native");
        env.setDspOpBackendPriority("declarable/matmul=native");
        env.setDspOpLaneRoute("declarable/add=translated");

        String[] unknownKeys = {
                "declarable/not_a_registered_op_xyz",
                "not_a_registered_row_xyz",
                "declarable/"
        };
        for (String key : unknownKeys) {
            RuntimeException eager = assertThrows(RuntimeException.class,
                    () -> env.setOpHelperPriority(key + "=native"), key);
            assertTrue(causeChainMessages(eager).contains(key),
                    "eager error must name the unknown key '" + key + "': " + causeChainMessages(eager));
            RuntimeException graphLane = assertThrows(RuntimeException.class,
                    () -> env.setDspOpBackendPriority(key + "=native"), key);
            assertTrue(causeChainMessages(graphLane).contains(key),
                    "graph-lane error must name the unknown key '" + key + "': " + causeChainMessages(graphLane));
            RuntimeException inLane = assertThrows(RuntimeException.class,
                    () -> env.setDspOpLaneRoute(key + "=translated"), key);
            assertTrue(causeChainMessages(inLane).contains(key),
                    "in-lane error must name the unknown key '" + key + "': " + causeChainMessages(inLane));
        }
        assertEquals("declarable/matmul=native", env.opHelperPriority(),
                "a rejected rule must leave the previous eager rules exactly as they were");
        assertEquals("declarable/matmul=native", env.dspOpBackendPriority(),
                "a rejected rule must leave the previous graph-lane rules exactly as they were");
        assertEquals("declarable/add=translated", env.dspOpLaneRoute(),
                "a rejected rule must leave the previous in-lane rules exactly as they were");
        env.setOpHelperPriority("");
        env.setDspOpBackendPriority("");
        env.setDspOpLaneRoute("");
    }

    /**
     * A KernelSpec row name is a rule key at both DSP levels, not only in-lane: the graph-lane level
     * resolves the same ordered key list (legacy identity, declarable op, row) the in-lane level does.
     */
    @Test
    void kernelSpecRowNameIsARuleKeyAtBothDspLevels() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        env.setDspOpBackendPriority("matmul=native");
        assertEquals("matmul=native", env.dspOpBackendPriority());
        env.setDspOpLaneRoute("matmul=translated");
        assertEquals("matmul=translated", env.dspOpLaneRoute());
        env.setDspOpBackendPriority("");
        env.setDspOpLaneRoute("");
    }
}
