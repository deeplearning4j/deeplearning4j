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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.fail;

/**
 * Deterministic witness for the frozen-pin question of unit 5 (rulings 566b5c2b, 1310608e).
 *
 * <p>{@code replacePlanFrozenRefsForCurrentState} (NativeDynamicShapePlan.cpp) pins every output slot's DataBuffer
 * when the plan seals, without testing {@code isDynamicShape}. A dynamic slot then takes fresh storage at its next
 * extent, so the seal-time buffer is released by its owner while the plan still tracks a pin on it. The plan's
 * tracked-ref counters expose this: every pin a plan adds must be removed by the plan, and no output identity may be
 * retired as "released externally while pinned".
 *
 * <p>The graph: {@code r = range(0, n, 1)} with a placeholder {@code n}. The plan key sees only n's scalar shape, so
 * one plan serves every n, while r's extent follows n's value. A view over r ({@code reshape(r * 2, -1, 1)}) and a
 * fixed-shape reduction ({@code sum(r)}) consume it.
 *
 * <p>Pre-seal alternation cannot be forced: AUTO_SEAL fires inside the plan's first native execute, so a plan has no
 * pre-seal execution at which n could alternate. What the alternation was meant to establish, that r's slot is
 * classified dynamic before the seal pins are taken, holds statically: the external-shape-control closure marks it
 * {@code isDynamicShape} at plan construction. The test asserts that ordering from the diagnostic ring instead.
 *
 * <ul>
 *   <li>{@code holdUntilReplaying = false}: n changes on the execution right after seal (SHAPES_FROZEN).</li>
 *   <li>{@code holdUntilReplaying = true}: n is held until the plan reports REPLAYING, then changes.</li>
 * </ul>
 *
 * <p>RED: a LIFECYCLE VIOLATION, a wrong value, a different plan, REPLAYING not reached, or a pin left on a buffer
 * the slot no longer owns. GREEN: one plan serves every n exactly and its pins balance.
 */
@Slf4j
@Tag("dsp")
@DisplayName("DSP: a value-dependent-shape slot pinned at seal, then executed at other shapes")
public class DspDynamicSlotPinWitnessTest {

    private static final int MAX_WARMUP_EXECUTIONS = 24;
    private static final int MAX_HOLD_EXECUTIONS = 16;
    private static final int HOLD_N = 3;
    private static final int[] AFTER_SEAL = {8, 3, 12, 5, 12, 2};
    /** PlanPhase native codes (NativeDynamicShapePlan.h). */
    private static final int PHASE_REPLAYING = 2;

    /** DSP_DIAG_RING_SIZE (DspDiagnostics.h): getJsonReport() dumps only the newest this-many events. */
    private static final int RING_SIZE = 65536;
    /** One categoryStats entry of the JSON report; it counts every event recorded since clear(). */
    private static final Pattern CATEGORY_EVENTS = Pattern.compile("\"([A-Z_]+)\": \\{ \"events\": (\\d+)");
    private static final Pattern MESSAGE = Pattern.compile("\"message\": \"((?:[^\"\\\\]|\\\\.)*)\"");
    private static final Pattern RANGE_DYNAMIC = Pattern.compile("slot \\d+ \\(range\\) marked isDynamicShape");
    private static final Pattern ADDED =
            Pattern.compile("added tracked frozen refs for current state .*?outputSlotRefs=(\\d+)");
    private static final Pattern REMOVED =
            Pattern.compile("removed tracked frozen refs before identity teardown .*?outputSlotRefs=(\\d+)");
    private static final Pattern RETIRED = Pattern.compile(
            "retired (\\d+) protected \\+ (\\d+) output buffer identities released externally while pinned");
    /** Events printed before each PINNED_BUFFER_DESTROYED (NativeDynamicShapePlan.cpp): they name the deleter. */
    private static final int DESTROY_CONTEXT = 6;

    private SameDiff sd;

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    @AfterEach
    public void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    @ParameterizedTest(name = "holdUntilReplaying={0}")
    @ValueSource(booleans = {false, true})
    public void sealedPlanServesEveryRangeExtentWithoutStalePins(boolean holdUntilReplaying) {
        List<String> failures = new ArrayList<>();
        List<String> phaseTrail = new ArrayList<>();
        List<String> messages;
        String report;
        boolean replayingReached = false;
        int executions = 0;
        try (DspDiagnostics.Scope ignored = DspDiagnostics.scope(
                DspDiagnostics.MEMORY | DspDiagnostics.SHAPE | DspDiagnostics.COMPILE | DspDiagnostics.EXECUTE)) {
            DspDiagnostics.clear();
            sd = graph();

            boolean sealed = false;
            while (executions < MAX_WARMUP_EXECUTIONS && !sealed) {
                if (!execute(HOLD_N, "warmup #" + executions, failures)) break;
                executions++;
                DspHandle handle = sd.dsp();
                sealed = handle.isCompiled() && handle.isCompilationSealed();
                phaseTrail.add("n=" + HOLD_N + ":" + handle.planPhase());
            }
            if (!failures.isEmpty()) fail(String.join("\n", failures));
            if (!sealed) {
                fail("the plan did not seal within " + MAX_WARMUP_EXECUTIONS + " executions: "
                        + sd.dsp().planSummary());
            }
            long plan = sd.dsp().getNativePlanHandle().address();
            int executeCount = sd.dsp().executeCount();
            log.info("sealed after {} executions (holdUntilReplaying={}); plan 0x{} phase {}", executions,
                    holdUntilReplaying, Long.toHexString(plan), sd.dsp().planPhase());

            if (holdUntilReplaying) {
                for (int hold = 0; hold < MAX_HOLD_EXECUTIONS && !replayingReached; hold++) {
                    String context = "hold n=" + HOLD_N + " #" + hold;
                    if (!execute(HOLD_N, context, failures)) break;
                    executeCount = checkSamePlan(context, plan, executeCount, failures);
                    int phase = sd.dsp().planPhase();
                    phaseTrail.add("n=" + HOLD_N + ":" + phase);
                    replayingReached = phase == PHASE_REPLAYING;
                }
                if (!replayingReached) {
                    failures.add("the plan did not reach REPLAYING within " + MAX_HOLD_EXECUTIONS
                            + " executions at constant n=" + HOLD_N + "; phases " + phaseTrail
                            + "; frozenExecCount=" + sd.dsp().frozenExecCount() + "; " + sd.dsp().planSummary());
                } else {
                    log.info("REPLAYING after {} executions at n={}; frozenExecCount={} totalGraphReplays={}",
                            phaseTrail.size(), HOLD_N, sd.dsp().frozenExecCount(), sd.dsp().totalGraphReplays());
                }
            }

            if (failures.isEmpty()) {
                for (int value : AFTER_SEAL) {
                    for (int repeat = 0; repeat < 2; repeat++) {
                        String context = "after seal n=" + value + " #" + repeat;
                        if (!execute(value, context, failures)) break;
                        executeCount = checkSamePlan(context, plan, executeCount, failures);
                        phaseTrail.add("n=" + value + ":" + sd.dsp().planPhase());
                    }
                }
            }

            // Plan teardown releases its pins; the counters are read only after it ran.
            sd.close();
            sd = null;
            report = DspDiagnostics.getJsonReport();
            messages = messages(report);
        }
        log.info("phase trail (holdUntilReplaying={}): {}", holdUntilReplaying, phaseTrail);

        if (holdUntilReplaying && !replayingReached) {
            List<String> blocks = new ArrayList<>();
            for (String text : messages) {
                if (text.contains("PHASE_BLOCK") || text.contains("PHASE_TRANSITION")) blocks.add(text);
                if (blocks.size() == 8) break;
            }
            failures.add("phase evidence: " + (blocks.isEmpty() ? "no PHASE_BLOCK/PHASE_TRANSITION event" : blocks));
        }
        checkRingComplete(report, messages, failures);
        checkPins(messages, failures);

        if (!failures.isEmpty()) {
            fail(failures.size() + " failures (holdUntilReplaying=" + holdUntilReplaying + "):\n"
                    + String.join("\n", failures));
        }
    }

    private static SameDiff graph() {
        SameDiff graph = SameDiff.create();
        SDVariable n = graph.placeHolder("n", DataType.INT);
        SDVariable from = graph.constant("from", Nd4j.scalar(0));
        SDVariable step = graph.constant("step", Nd4j.scalar(1));
        SDVariable r = graph.range("r", from, n, step, DataType.FLOAT);
        graph.reshape("y", r.mul(2.0), -1, 1);
        graph.sum("s", r);
        graph.setDspAutoCompileEnabled(true);
        graph.setDspNativeAutoCompileEnabled(true);
        graph.setGraphExecutionMode(GraphExecutionMode.AUTO);
        return graph;
    }

    /**
     * The tracked-ref ledger of one plan, from creation through teardown:
     * <ul>
     *   <li>r's slot is classified dynamic before the first pin round (the seal);</li>
     *   <li>no output identity is retired as released externally while pinned (a pin on a buffer its slot no longer
     *       owns);</li>
     *   <li>every output-slot pin the plan added is removed by the plan.</li>
     * </ul>
     */
    private static void checkPins(List<String> messages, List<String> failures) {
        int firstDynamic = -1;
        int firstPinRound = -1;
        long added = 0;
        long removed = 0;
        long retiredOutput = 0;
        int teardowns = 0;
        List<String> retiredEvents = new ArrayList<>();
        List<String> destroyedPins = new ArrayList<>();
        for (int i = 0; i < messages.size(); i++) {
            String text = messages.get(i);
            if (firstDynamic < 0 && RANGE_DYNAMIC.matcher(text).find()) firstDynamic = i;
            Matcher m = ADDED.matcher(text);
            if (m.find()) {
                if (firstPinRound < 0) firstPinRound = i;
                added += Long.parseLong(m.group(1));
            }
            m = REMOVED.matcher(text);
            if (m.find()) {
                teardowns++;
                removed += Long.parseLong(m.group(1));
            }
            m = RETIRED.matcher(text);
            if (m.find()) {
                long output = Long.parseLong(m.group(2));
                retiredOutput += output;
                if (output > 0) retiredEvents.add(text);
            }
            if (text.startsWith("PINNED_BUFFER_DESTROYED")) {
                destroyedPins.add(String.join(" | ", messages.subList(Math.max(0, i - DESTROY_CONTEXT), i + 1)));
            }
        }
        log.info("pin ledger: rangeDynamicEvent={} firstPinRound={} added={} removed={} retiredOutput={} releases={}",
                firstDynamic, firstPinRound, added, removed, retiredOutput, teardowns);

        if (firstPinRound < 0) {
            failures.add("no 'added tracked frozen refs' event: the plan never pinned (MEMORY not recorded?)");
        }
        if (firstDynamic < 0) {
            failures.add("no 'slot N (range) marked isDynamicShape' event: r's slot was never classified dynamic");
        } else if (firstPinRound >= 0 && firstDynamic > firstPinRound) {
            failures.add("r's slot was classified dynamic (event " + firstDynamic + ") only after the first pin round"
                    + " (event " + firstPinRound + ")");
        }
        if (teardowns == 0) {
            failures.add("no 'removed tracked frozen refs' event: plan teardown did not run inside the test");
        }
        if (retiredOutput != 0) {
            failures.add("STALE PIN: " + retiredOutput + " output buffer identities were released externally while"
                    + " pinned " + retiredEvents
                    + (destroyedPins.isEmpty() ? "; no PINNED_BUFFER_DESTROYED event recorded"
                            : "; destroyed while pinned, with the preceding events: " + destroyedPins));
        }
        if (teardowns > 0 && added != removed + retiredOutput) {
            failures.add("pin ledger does not close: added=" + added + " removed=" + removed + " retiredOutput="
                    + retiredOutput);
        } else if (teardowns > 0 && added != removed) {
            failures.add("pin ledger: the plan removed " + removed + " of " + added + " output-slot pins it added");
        }
    }

    /**
     * The ledger is evidence only when the ring still holds every event the scope recorded. The report's categoryStats
     * count each recorded event and the ring keeps only the newest {@link #RING_SIZE}, so the recorded total must equal
     * the dumped event count. Otherwise the oldest events (plan construction, the first pin round) are gone, and the
     * failure names what flooded the ring.
     */
    private static void checkRingComplete(String report, List<String> messages, List<String> failures) {
        long recorded = 0;
        Map<String, Long> perCategory = new LinkedHashMap<>();
        Matcher m = CATEGORY_EVENTS.matcher(report == null ? "" : report);
        while (m.find()) {
            long events = Long.parseLong(m.group(2));
            perCategory.put(m.group(1), events);
            recorded += events;
        }
        log.info("diagnostic ring: recorded={} dumped={} ringSize={} perCategory={}", recorded, messages.size(),
                RING_SIZE, perCategory);
        if (recorded == messages.size()) return;
        // Each DB_DELETE_BUFFERS is charged to the latest preceding non-delete event: the phase that was running
        // when those buffers were destroyed.
        Map<String, Integer> prefixes = new HashMap<>();
        Map<String, Integer> deletePhases = new HashMap<>();
        String phase = "(before any other event)";
        for (String text : messages) {
            String prefix = normalizedPrefix(text);
            prefixes.merge(prefix, 1, Integer::sum);
            if (text.startsWith("DB_DELETE_BUFFERS")) {
                deletePhases.merge(phase, 1, Integer::sum);
            } else {
                phase = prefix;
            }
        }
        failures.add((recorded > RING_SIZE ? "RING WRAPPED" : "RING INCOMPLETE") + ": the scope recorded " + recorded
                + " events " + perCategory + " but the report holds " + messages.size() + " (ring " + RING_SIZE
                + "); the ledger below is incomplete. Top surviving message prefixes: " + top(prefixes)
                + "; DB_DELETE_BUFFERS by preceding event: " + top(deletePhases));
    }

    /** The first four words with addresses and numbers folded, so distinct buffers and counts group together. */
    private static String normalizedPrefix(String text) {
        String folded = text.replaceAll("0x[0-9a-fA-F]+", "0x#").replaceAll("[0-9]+", "#");
        String[] words = folded.split(" ", 5);
        return String.join(" ", Arrays.copyOf(words, Math.min(4, words.length)));
    }

    private static List<String> top(Map<String, Integer> counts) {
        return counts.entrySet().stream()
                .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
                .limit(8)
                .map(e -> e.getKey() + "=" + e.getValue())
                .collect(Collectors.toList());
    }

    private static List<String> messages(String report) {
        List<String> messages = new ArrayList<>();
        if (report == null) return messages;
        Matcher m = MESSAGE.matcher(report);
        while (m.find()) messages.add(m.group(1));
        return messages;
    }

    private int checkSamePlan(String context, long plan, int executeCount, List<String> failures) {
        DspHandle handle = sd.dsp();
        long now = handle.getNativePlanHandle().address();
        if (now != plan) {
            failures.add(context + ": served by plan 0x" + Long.toHexString(now) + ", not the sealed plan 0x"
                    + Long.toHexString(plan) + " (the witness needs one plan across extents)");
        }
        if (handle.executeCount() <= executeCount) {
            failures.add(context + ": the sealed plan's execute count did not advance (" + handle.executeCount() + ")");
        }
        return handle.executeCount();
    }

    /** One execution at n = value, checked exactly; false when it threw (the cause is recorded). */
    private boolean execute(int value, String context, List<String> failures) {
        Map<String, INDArray> inputs = new LinkedHashMap<>();
        INDArray n = Nd4j.scalar(value);
        inputs.put("n", n);
        Map<String, INDArray> out;
        try {
            out = sd.output(inputs, "y", "s");
        } catch (RuntimeException e) {
            failures.add(context + ": threw " + reason(e)
                    + (reason(e).contains("LIFECYCLE VIOLATION") ? "  <-- the pinned buffer was mutated" : ""));
            return false;
        }
        INDArray y = out.get("y");
        INDArray s = out.get("s");
        if (y == null || !Arrays.equals(y.shape(), new long[] {value, 1})) {
            failures.add(context + ": y has shape " + (y == null ? "null" : Arrays.toString(y.shape()))
                    + ", expected [" + value + ", 1]");
        } else {
            for (int i = 0; i < value; i++) {
                if (y.getDouble(i, 0) != 2.0 * i) {
                    failures.add(context + ": y[" + i + "] = " + y.getDouble(i, 0) + ", expected " + (2.0 * i));
                    break;
                }
            }
        }
        double expectedSum = value * (value - 1) / 2.0;
        if (s == null || s.getDouble(0) != expectedSum) {
            failures.add(context + ": s = " + (s == null ? "null" : s.getDouble(0)) + ", expected " + expectedSum);
        }
        return true;
    }

    private static String reason(Throwable e) {
        StringBuilder text = new StringBuilder(String.valueOf(e.getMessage()).split("\n")[0]);
        Throwable cause = e.getCause();
        while (cause != null && cause != cause.getCause()) {
            text.append(" <- ").append(String.valueOf(cause.getMessage()).split("\n")[0]);
            cause = cause.getCause();
        }
        return text.toString();
    }
}
