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
package org.eclipse.deeplearning4j.nd4j.backends;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The slot-keyed emitted-primitive witness on Vulkan's per-stage pipeline cache (EmissionEvidence.h,
 * rememberEmittedStage / logEmittedWitness; rulings 79e2ad1c and 1e85697e).
 *
 * <p>Each stage of a row dispatch is its own pipeline-cache entry: a stage lowered fresh runs its emission, a stage
 * served from memory, the evicted tier, a bundle or the Tier-1 disk cache emits nothing. Each emitted stage files its
 * record into slot [dispatch][stage]; the recorder publishes the union only when every slot is filled, else a typed
 * {@code UNWITNESSED stage k (reused from <tier>, not emitted in this process)} line. Before the slots, a record cleared
 * at stage 0 and published at the last stage mixed another dispatch's record into a program whose stage 0 was reused,
 * lost earlier stages when the last one was reused, and under-counted a reused middle stage.</p>
 *
 * <p>Run with {@code -Dbackend.artifactId=nd4j-vulkan}.</p>
 */
@Slf4j
@Tag(TagNames.VULKAN)
@DisplayName("Vulkan slot-keyed emitted-primitive witness")
public class VulkanEmittedWitnessSlotTest {

    private static final String ENGINE = "vulkan";
    private static final String ROW_DISPATCH = "rowdispatch:";

    /** A stage pipeline lookup (printed before every tier check), or the recorder's per-op summary. */
    private static final Pattern EVENT = Pattern.compile(
            "VulkanPipelineCache: cache (?:MISS|HIT) for op '(rowdispatch:[^']*):(\\d+)'"
                    + "|VulkanSegmentRecorder: recorded opName=(\\S+?) program=\\S+ stages=(\\d+)");

    private static boolean vulkanBackend = false;
    private static NativeOps nativeOps;
    private static boolean vulkanDevicePresent = false;
    private static int selectedDeviceId = -1;
    private static boolean mlirEnabled = false;

    @BeforeAll
    static void setup() {
        vulkanBackend = Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
        if (!vulkanBackend) {
            log.warn("VulkanEmittedWitnessSlotTest: the active backend is not Vulkan -- run with -Dbackend.artifactId=nd4j-vulkan");
            return;
        }
        nativeOps = Nd4j.getNativeOps();
        vulkanDevicePresent = nativeOps.getAvailableDevices() > 0;
        if (vulkanDevicePresent) {
            VulkanTestDevices.Selection selection = VulkanTestDevices.select(nativeOps);
            selectedDeviceId = selection.deviceId();
            log.info("VulkanEmittedWitnessSlotTest selected {}", selection);
        }
        mlirEnabled = Nd4j.getEnvironment().isMlirEnabled();
    }

    private static void requireVulkanMlir() {
        assumeTrue(vulkanBackend, "Needs the Vulkan backend -- run with -Dbackend.artifactId=nd4j-vulkan");
        assumeTrue(vulkanDevicePresent, "getAvailableDevices()==0 -- no Vulkan device present");
        assumeTrue(mlirEnabled, "HAVE_MLIR=0 in this chip build -- no stage is ever lowered, so none emits");
        assertEquals(1, nativeOps.setDevice(selectedDeviceId),
                () -> "setDevice(" + selectedDeviceId + ") must succeed: " + nativeOps.lastErrorMessage());
    }

    // -- workloads ------------------------------------------------------------

    private static INDArray ramp(long... shape) {
        long n = 1;
        for (long d : shape) n *= d;
        float[] data = new float[(int) n];
        for (int i = 0; i < data.length; i++) data[i] = ((i % 97) - 48) * 0.013f;
        return Nd4j.create(data, shape);
    }

    /** One eager op, with its inputs made once so every run dispatches the identical call. */
    private static final class Candidate {
        final String name;
        final Supplier<INDArray> op;
        String opName;
        String kernelPrefix;
        int stages;
        String freshReport;

        Candidate(String name, Supplier<INDArray> op) {
            this.name = name;
            this.op = op;
        }

        String label(int stage) {
            return kernelPrefix + ":" + stage;
        }
    }

    /** Ops whose Vulkan row dispatch may span several stages, tried in order; the first with three or more is X. */
    private static List<Candidate> candidates() {
        INDArray rows = ramp(2, 1 << 17);
        INDArray vector = ramp(1 << 20);
        List<Candidate> out = new ArrayList<>();
        out.add(new Candidate("softmax[2,131072]", () -> Transforms.softmax(rows, true)));
        out.add(new Candidate("sum[1048576]", () -> vector.sum(0)));
        out.add(new Candidate("std[1048576]", () -> vector.std(0)));
        out.add(new Candidate("argMax[1048576]", () -> vector.argMax(0)));
        out.add(new Candidate("cumsum[1048576]", () -> vector.cumsum(0)));
        return out;
    }

    /** Y: another op, run between X's runs so the emitting thread's record holds a different dispatch's. */
    private static Supplier<INDArray> otherOp() {
        INDArray small = ramp(8, 8);
        return () -> Transforms.exp(small, true);
    }

    /** Runs one workload with an empty diagnostics ring and returns what it left. */
    private static String run(Supplier<INDArray> op) {
        DspDiagnostics.clear();
        INDArray out = op.get();
        Nd4j.getExecutioner().commit();
        assertNotNull(out, "the workload produced no output");
        assertTrue(out.length() > 0, "the workload produced an empty output");
        return DspDiagnostics.getJsonReport();
    }

    /** Records X's op, row-dispatch kernel label and stage count from a fresh run, if it has 3+ stages. */
    private static boolean scan(Candidate c, String report, StringBuilder seen) {
        Map<String, Set<Integer>> pending = new LinkedHashMap<>();
        Matcher m = EVENT.matcher(report);
        while (m.find()) {
            if (m.group(1) != null) {
                pending.computeIfAbsent(m.group(1), k -> new TreeSet<>()).add(Integer.parseInt(m.group(2)));
                continue;
            }
            String op = m.group(3);
            int stages = Integer.parseInt(m.group(4));
            seen.append(c.name).append(": recorded ").append(op).append(" stages=").append(stages)
                    .append(" after ").append(pending).append('\n');
            if (stages >= 3) {
                for (Map.Entry<String, Set<Integer>> e : pending.entrySet()) {
                    Set<Integer> all = new TreeSet<>();
                    for (int s = 0; s < stages; s++) all.add(s);
                    if (!e.getValue().equals(all)) continue;
                    c.opName = op;
                    c.kernelPrefix = e.getKey();
                    c.stages = stages;
                    c.freshReport = report;
                    return true;
                }
            }
            pending.clear();
        }
        return false;
    }

    /** Every row-dispatch kernel label prefix a report looked up. */
    private static Set<String> kernelPrefixes(String report) {
        Set<String> out = new LinkedHashSet<>();
        Matcher m = EVENT.matcher(report);
        while (m.find()) if (m.group(1) != null) out.add(m.group(1));
        return out;
    }

    /** One op's witness lines in a report. */
    private static final class Witness {
        final List<String> primitives = new ArrayList<>();
        final List<Boolean> primitivesCached = new ArrayList<>();
        final List<String> counts = new ArrayList<>();
        final List<Boolean> countsCached = new ArrayList<>();
        final Map<Integer, String> unwitnessed = new TreeMap<>();

        @Override
        public String toString() {
            return "primitives=" + primitives + " cached=" + primitivesCached + " counts=" + counts + " cached="
                    + countsCached + " unwitnessed=" + unwitnessed;
        }
    }

    private static Witness witness(String op, String report) {
        String head = "(?<![\\w])" + Pattern.quote(ENGINE) + ": " + Pattern.quote(op);
        Witness w = new Witness();
        Matcher p = Pattern.compile(head + " emitted primitives (expr=\\[[^\\]]*\\] tensor=\\[[^\\]]*\\])( \\(cached\\))?")
                .matcher(report);
        while (p.find()) {
            w.primitives.add(p.group(1));
            w.primitivesCached.add(p.group(2) != null);
        }
        Matcher c = Pattern.compile(head + " EMITTED_COUNTS (expr=\\[[^\\]]*\\] tensor=\\[[^\\]]*\\])( \\(cached\\))?")
                .matcher(report);
        while (c.find()) {
            w.counts.add(c.group(1));
            w.countsCached.add(c.group(2) != null);
        }
        Matcher u = Pattern.compile(head + " emitted primitives UNWITNESSED stage (\\d+) \\(reused from ([^,]+), not emitted in this process\\)")
                .matcher(report);
        while (u.find()) w.unwitnessed.put(Integer.parseInt(u.group(1)), u.group(2));
        return w;
    }

    private static String lookup(String verdict, String label) {
        return "VulkanPipelineCache: cache " + verdict + " for op '" + label + "'";
    }

    // -- test -----------------------------------------------------------------

    @Test
    @DisplayName("a dispatch's witness is the union of its stage slots, whichever stages a cache tier served")
    void witnessIsTheStageSlotUnionUnderPerStageReuse() {
        requireVulkanMlir();
        int previousLevel = nativeOps.dspDiagGetLevel();
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE | DspDiagnostics.GRAPH_REPLAY)) {
            DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
            // Every row-dispatch stage lowers afresh from here, and no slot from an earlier test survives.
            nativeOps.invalidateVulkanPipelinesNamed(ROW_DISPATCH);
            nativeOps.forgetEmittedWitnesses();

            Candidate x = null;
            StringBuilder seen = new StringBuilder();
            for (Candidate c : candidates()) {
                if (scan(c, run(c.op), seen)) {
                    x = c;
                    break;
                }
            }
            assertNotNull(x, "no candidate op recorded a row dispatch of 3+ stages on this device:\n" + seen);
            final Candidate chosen = x;
            final int last = chosen.stages - 1;
            log.info("X = {} ({}, {} stages, kernel {})", chosen.name, chosen.opName, chosen.stages, chosen.kernelPrefix);

            // The fresh run: every stage lowered here, so the witness is complete and not cached.
            Witness fresh = witness(chosen.opName, chosen.freshReport);
            for (int s = 0; s <= last; s++)
                assertTrue(chosen.freshReport.contains(lookup("MISS", chosen.label(s))),
                        "the fresh run looked stage " + s + " up as a miss: " + chosen.freshReport);
            assertFalse(fresh.primitives.isEmpty(), "fresh run: no emitted primitives line for " + chosen.opName + ": " + fresh);
            assertFalse(fresh.counts.isEmpty(), "fresh run: no EMITTED_COUNTS line for " + chosen.opName + ": " + fresh);
            assertTrue(fresh.unwitnessed.isEmpty(), "fresh run: UNWITNESSED stages " + fresh);
            final String full = fresh.primitives.get(0);
            final String fullCounts = fresh.counts.get(0);
            for (String line : fresh.primitives) assertEquals(full, line, "fresh run: witness lines differ: " + fresh);
            for (String line : fresh.counts) assertEquals(fullCounts, line, "fresh run: EMITTED_COUNTS lines differ: " + fresh);
            assertFalse(fresh.primitivesCached.contains(true), "fresh run published a cached witness: " + fresh);
            System.out.println("slot witness X=" + chosen.opName + " stages=" + chosen.stages + " primitives " + full
                    + " EMITTED_COUNTS " + fullCounts);

            Supplier<INDArray> y = otherOp();
            Set<String> yKernels = kernelPrefixes(run(y));
            assertFalse(yKernels.contains(chosen.kernelPrefix),
                    "Y must dispatch kernels of its own, not X's " + chosen.kernelPrefix + ": " + yKernels);

            // Stage 0 reused / last fresh, the reverse, and stages 0 and last fresh around a reused middle.
            int[][] cases = {{last}, {0}, {0, last}};
            for (int[] lowered : cases) {
                Set<Integer> fresher = new TreeSet<>();
                for (int s : lowered) {
                    fresher.add(s);
                    assertEquals(1, nativeOps.invalidateVulkanPipelinesNamed(chosen.label(s)),
                            "invalidating " + chosen.label(s) + " retires exactly its one pipeline");
                }
                run(y);
                String report = run(chosen.op);
                String context = "stages " + fresher + " lowered, the rest reused";
                for (int s = 0; s <= last; s++) {
                    String verdict = fresher.contains(s) ? "MISS" : "HIT";
                    assertTrue(report.contains(lookup(verdict, chosen.label(s))),
                            context + ": stage " + s + " was a cache " + verdict + ": " + report);
                }
                Witness w = witness(chosen.opName, report);
                assertTrue(w.unwitnessed.isEmpty(), context + ": UNWITNESSED " + w);
                assertFalse(w.primitives.isEmpty(), context + ": no emitted primitives line " + w);
                assertFalse(w.counts.isEmpty(), context + ": no EMITTED_COUNTS line " + w);
                for (String line : w.primitives) assertEquals(full, line, context + ": the witness is not the full union");
                for (String line : w.counts) assertEquals(fullCounts, line, context + ": EMITTED_COUNTS is not the full union");
                assertTrue(w.primitivesCached.contains(true), context + ": a reuse published no (cached) witness " + w);
                assertTrue(w.countsCached.contains(true), context + ": a reuse published no (cached) EMITTED_COUNTS " + w);
            }

            // Slots forgotten: only the last stage lowers again, so stages 0..last-1 were not emitted in this
            // process as far as the witness knows -- it says so instead of publishing a partial record.
            nativeOps.forgetEmittedWitnesses();
            assertEquals(1, nativeOps.invalidateVulkanPipelinesNamed(chosen.label(last)),
                    "invalidating " + chosen.label(last) + " retires exactly its one pipeline");
            run(y);
            String report = run(chosen.op);
            Witness w = witness(chosen.opName, report);
            assertTrue(w.primitives.isEmpty(), "a partly reused program published emitted primitives: " + w);
            assertTrue(w.counts.isEmpty(), "a partly reused program published EMITTED_COUNTS: " + w);
            Set<Integer> expected = new TreeSet<>();
            for (int s = 0; s < last; s++) expected.add(s);
            assertEquals(expected, w.unwitnessed.keySet(), "the UNWITNESSED stages are exactly the reused ones: " + w);
            for (Map.Entry<Integer, String> e : w.unwitnessed.entrySet())
                assertTrue(e.getValue().equals("memory") || e.getValue().equals("evicted"),
                        "stage " + e.getKey() + " was reused from the in-process cache, not " + e.getValue());
        }
    }
}
