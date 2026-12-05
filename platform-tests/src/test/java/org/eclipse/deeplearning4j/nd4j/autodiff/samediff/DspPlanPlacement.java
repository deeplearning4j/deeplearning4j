/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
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

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bytedeco.javacpp.Pointer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Slot placement exactly as the native plan reports it, for tests that must not assume which
 * lane lowers which op. Lowering coverage moves whenever a lane gains a KernelSpec row, so a
 * test expectation of the form "op X stays native" or "op Y compiles" breaks on every coverage
 * improvement. Tests instead read the plan's own reports and check that they agree with each
 * other:
 * <ul>
 *   <li>the per-segment compilation audit ({@code getPlanSegmentCompilationAudit}): which slots
 *       the segment's lowering lane compiled and which it left native, with the lane's reason;</li>
 *   <li>the replay schedule (gap units, island units, gap slots, replay mode);</li>
 *   <li>the central KernelSpec admission of each segment ({@code getPlanSegmentsSummaryJson}
 *       {@code rows}, or the {@code admission} rejection).</li>
 * </ul>
 * The op histogram of the segments summary carries names only and is deliberately not used.
 */
public final class DspPlanPlacement {

    private DspPlanPlacement() {
    }

    /** One plan segment: its audit, its replay schedule and its KernelSpec admission. */
    public static final class Segment {
        public final int index;
        public final int startSlot;
        public final int endSlot;
        /** The lane that compiled the segment, as the audit names it; empty when none did. */
        public final String compiledByBackend;
        /** Slots the audit reports compiled by the segment's lane, ascending. */
        public final List<Integer> compiledSlots;
        /** Slots the audit reports left native, with the lane's reason. */
        public final Map<Integer, String> nativeSlots;
        public final int gapUnits;
        public final int islandUnits;
        public final int gapSlots;
        public final int replayMode;
        /** KernelSpec rows admitted for the whole segment, or empty when the admission rejected it. */
        public final List<String> admittedRows;
        /** The admission rejection, or empty when the whole segment was admitted. */
        public final String admissionRejection;

        Segment(int index, int startSlot, int endSlot, String compiledByBackend, List<Integer> compiledSlots,
                Map<Integer, String> nativeSlots, int gapUnits, int islandUnits, int gapSlots, int replayMode,
                List<String> admittedRows, String admissionRejection) {
            this.index = index;
            this.startSlot = startSlot;
            this.endSlot = endSlot;
            this.compiledByBackend = compiledByBackend;
            this.compiledSlots = Collections.unmodifiableList(compiledSlots);
            this.nativeSlots = Collections.unmodifiableMap(nativeSlots);
            this.gapUnits = gapUnits;
            this.islandUnits = islandUnits;
            this.gapSlots = gapSlots;
            this.replayMode = replayMode;
            this.admittedRows = Collections.unmodifiableList(admittedRows);
            this.admissionRejection = admissionRejection;
        }

        public int numSlots() {
            return endSlot - startSlot + 1;
        }

        public boolean contains(int slot) {
            return slot >= startSlot && slot <= endSlot;
        }

        /** True when a lowering lane audited every slot of the segment. */
        public boolean audited() {
            return compiledSlots.size() + nativeSlots.size() == numSlots();
        }

        /** True when the audit reports both compiled and native slots in this segment. */
        public boolean mixesCompiledAndNative() {
            return !compiledSlots.isEmpty() && !nativeSlots.isEmpty();
        }

        public boolean hasCompositeSchedule() {
            return gapUnits + islandUnits > 0;
        }

        /** True when the central KernelSpec admission admitted every slot of the segment. */
        public boolean admitted() {
            return !admittedRows.isEmpty();
        }

        @Override
        public String toString() {
            return "seg[" + index + "] [" + startSlot + "-" + endSlot + "] lane='" + compiledByBackend
                    + "' compiled=" + compiledSlots + " native=" + nativeSlots.keySet()
                    + " gapUnits=" + gapUnits + " islandUnits=" + islandUnits + " gapSlots=" + gapSlots
                    + " replayMode=" + replayMode
                    + (admitted() ? " admittedRows=" + admittedRows : " admission='" + admissionRejection + "'");
        }
    }

    /** Every segment of the plan, in segment order, as the plan reports it now. */
    public static List<Segment> segments(SameDiff sd) {
        Pointer handle = DspPlanAssertions.getPlanHandleForQuery(sd);
        NativeOps ops = Nd4j.getNativeOps();
        int count = ops.getPlanSegmentCount(handle);
        JsonArray summary = new JsonParser().parse(ops.getPlanSegmentsSummaryJson(handle)).getAsJsonArray();
        assertEquals(count, summary.size(), "the segments summary must cover every plan segment");
        List<Segment> segments = new ArrayList<>(count);
        for (int s = 0; s < count; s++) {
            JsonObject audit = new JsonParser().parse(ops.getPlanSegmentCompilationAudit(handle, s))
                    .getAsJsonObject();
            List<Integer> compiled = new ArrayList<>();
            Map<Integer, String> nativeSlots = new LinkedHashMap<>();
            JsonArray operations = audit.has("operations") ? audit.getAsJsonArray("operations") : new JsonArray();
            for (JsonElement element : operations) {
                JsonObject entry = element.getAsJsonObject();
                int slot = entry.get("slotIndex").getAsInt();
                if (entry.get("wasCompiled").getAsBoolean()) {
                    compiled.add(slot);
                } else {
                    nativeSlots.put(slot, entry.has("reason") ? entry.get("reason").getAsString() : "");
                }
            }
            JsonObject identity = summary.get(s).getAsJsonObject();
            List<String> rows = new ArrayList<>();
            if (identity.has("rows")) {
                for (JsonElement row : identity.getAsJsonArray("rows")) rows.add(row.getAsString());
            }
            String rejection = identity.has("admission") ? identity.get("admission").getAsString() : "";
            segments.add(new Segment(s,
                    identity.get("startSlot").getAsInt(),
                    identity.get("endSlot").getAsInt(),
                    audit.has("compiledByBackend") ? audit.get("compiledByBackend").getAsString() : "",
                    compiled, nativeSlots,
                    DspPlanAssertions.getSegmentGapUnitCount(sd, s),
                    DspPlanAssertions.getSegmentIslandUnitCount(sd, s),
                    DspPlanAssertions.getSegmentGapSlotCount(sd, s),
                    DspPlanAssertions.getSegmentReplayMode(sd, s),
                    rows, rejection));
        }
        return segments;
    }

    /** The segment holding {@code slot}. */
    public static Segment segmentOf(List<Segment> segments, int slot) {
        for (Segment segment : segments) {
            if (segment.contains(slot)) return segment;
        }
        throw new AssertionError("slot " + slot + " lies in no plan segment: " + segments);
    }

    /**
     * The plan's segments partition its slots: they are contiguous, ordered, and cover every slot
     * exactly once. How many segments there are is the planner's decision (device placement,
     * capture topology and lane capability all split segments) and is not asserted.
     */
    public static void assertSegmentsPartitionSlots(SameDiff sd, List<Segment> segments, String context) {
        int numSlots = Nd4j.getNativeOps().getPlanNumSlots(DspPlanAssertions.getPlanHandleForQuery(sd));
        assertTrue(!segments.isEmpty(), context + ": the plan reports no segment");
        int next = 0;
        for (Segment segment : segments) {
            assertEquals(next, segment.startSlot, context + ": segments must be contiguous and ordered: " + segments);
            assertTrue(segment.endSlot >= segment.startSlot, context + ": empty segment " + segment);
            next = segment.endSlot + 1;
        }
        assertEquals(numSlots, next, context + ": segments must cover all " + numSlots + " slots: " + segments);
    }

    /**
     * The replay schedule of every segment agrees with the segment's compilation audit and with
     * itself. For a segment with a composite schedule:
     * <ul>
     *   <li>the schedule's units cover the segment: gap slots never exceed the segment, and the
     *       segment has an island unit exactly when some slot is not a gap;</li>
     *   <li>islands are maximal non-gap runs separated by gap units, so there is at most one more
     *       island unit than gap units;</li>
     *   <li>every slot the audit reports native is a gap ({@code gapSlots >= native}) and every
     *       island slot is one the audit reports compiled. A compiled slot can still replay as a
     *       gap (a value-dependent shape keeps its sub-kernel live), so the bound is not an
     *       equality.</li>
     * </ul>
     * A segment the plan reports compiled by no lane, or one whose lane audited none of its
     * slots, has no island to replay.
     */
    public static void assertScheduleConsistentWithAudit(List<Segment> segments, String context) {
        for (Segment segment : segments) {
            String where = context + ": " + segment;
            if (!segment.hasCompositeSchedule()) continue;
            assertTrue(segment.gapSlots <= segment.numSlots(), where + ": more gap slots than slots");
            assertEquals(segment.gapSlots < segment.numSlots(), segment.islandUnits > 0,
                    where + ": a composite schedule has an island unit exactly when some slot is not a gap");
            assertTrue(segment.islandUnits <= segment.gapUnits + 1,
                    where + ": island units are separated by gap units");
            assertTrue(segment.audited() || segment.islandUnits == 0,
                    where + ": an island replays compiled slots, so its segment must carry a full compilation audit");
            if (segment.audited()) {
                assertTrue(segment.gapSlots >= segment.nativeSlots.size(),
                        where + ": every slot the audit reports native must replay as a gap");
                assertTrue(segment.numSlots() - segment.gapSlots <= segment.compiledSlots.size(),
                        where + ": every island slot must be a slot the audit reports compiled");
            }
        }
    }

    /**
     * Where the central KernelSpec admission admitted a whole segment to its lane, the lane's audit
     * must report every slot of that segment compiled: admission is the single source of the
     * lowering decision, and every emitter derives from it.
     */
    public static void assertAuditHonorsAdmission(List<Segment> segments, String context) {
        for (Segment segment : segments) {
            if (!segment.admitted() || !segment.audited()) continue;
            assertTrue(segment.nativeSlots.isEmpty(), context + ": the KernelSpec admission admitted every slot "
                    + "of " + segment + " but the lane's audit left slots native: " + segment.nativeSlots);
        }
    }

    /** Total slots the plan's audits report compiled by a lowering lane. */
    public static int compiledSlotCount(List<Segment> segments) {
        int compiled = 0;
        for (Segment segment : segments) compiled += segment.compiledSlots.size();
        return compiled;
    }
}
