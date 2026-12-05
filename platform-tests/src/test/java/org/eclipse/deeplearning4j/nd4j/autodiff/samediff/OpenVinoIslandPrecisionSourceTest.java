/*
 *  ******************************************************************************
 *  *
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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * The inference precision an OpenVINO island is compiled under is one its dispatches allow, and the most
 * specialised one they share.
 *
 * <p>An island is compiled under one precision decided over all of its dispatches: BFLOAT16 (an explicit
 * per-compile request) when the host computes BFLOAT16 natively and every dispatch of the island computes it,
 * FLOAT32 otherwise. {@code OpenVinoGraphBackend::islandPrecisionsOf} states the precisions a dispatch can be
 * compiled under (BFLOAT16 and FLOAT32 for a BFLOAT16-compute dispatch on such a host, FLOAT32 alone for every
 * other), the emission probe compiles a row under every member of that set, and {@code islandPrecision} picks the
 * island's precision from the sets. The precision the island build picks is therefore one the probe compiled the
 * row under, for the BFLOAT16-only island and the mixed island alike.
 *
 * <p>The native self-check ({@code OpenVinoGraphBackend::islandPrecisionSelfCheckReport}, read through
 * {@code NativeOps#openVinoIslandPrecisionSelfCheckReport}) builds islands from the dispatches the OpenVINO lane
 * admits for the catalog's rows: the empty island, a FLOAT32-compute dispatch alone, each BFLOAT16-compute
 * dispatch alone and beside the FLOAT32 one in both orders, and every BFLOAT16-compute dispatch together. It
 * reports, per island, the precision the build picks and whether that precision is in every dispatch's set and is
 * the most specialised one the sets share. These cases assert on that report. They do not substitute for
 * execution: {@link OpenVinoRandomBfloat16CarrierTest} builds a BFLOAT16 row alone and beside a FLOAT32 op and
 * compares the draws with the native sampler.
 *
 * <p>A build without the OpenVINO backend answers one line saying so: the first case asserts that line, and the
 * others have no island to judge.
 */
@Tag("dsp")
class OpenVinoIslandPrecisionSourceTest {
    private static final String ABSENT = "openvino=absent reason=HAVE_OPENVINO not compiled into this build";

    /** The island shapes the report names, in its order. */
    private static final List<String> SHAPES = List.of(
            "empty", "f32-alone", "bf16-alone", "bf16-then-f32", "f32-then-bf16", "bf16-all");

    private static final Pattern HEADER = Pattern.compile(
            "^ISLAND_PRECISION_SELF_CHECK openvino=compiled nativeBf16=([01]) devices=(\\d+) bf16Dispatches=(\\d+)"
                    + " f32Companion=(\\S+)$", Pattern.MULTILINE);
    private static final Pattern ISLAND = Pattern.compile(
            "^ISLAND_PRECISION (OK|FAIL) shape=(\\S+) members=(\\d+) devices=(\\S+) rows=(\\S+) compute=(\\S+)"
                    + " precision=(bf16|f32) allowed=(\\S+) member=([01]) mostSpecialised=([01])$",
            Pattern.MULTILINE);
    private static final Pattern SHAPE = Pattern.compile(
            "^ISLAND_PRECISION_SHAPE shape=(\\S+) cases=(\\d+) failures=(\\d+)$", Pattern.MULTILINE);
    private static final Pattern ISSUES = Pattern.compile("^ISLAND_PRECISION_ISSUES count=(\\d+)$", Pattern.MULTILINE);
    private static final Pattern FAILED = Pattern.compile("^ISLAND_PRECISION FAIL", Pattern.MULTILINE);

    /** The ISLAND_PRECISION_SELF_CHECK line. */
    private static final class Header {
        final boolean nativeBf16;
        final int bf16Dispatches;
        final String f32Companion;

        Header(Matcher m) {
            nativeBf16 = "1".equals(m.group(1));
            bf16Dispatches = Integer.parseInt(m.group(3));
            f32Companion = m.group(4);
        }
    }

    /** One ISLAND_PRECISION line. */
    private static final class Island {
        final String line;
        final boolean ok;
        final String shape;
        final int members;
        final String compute;
        final String precision;
        final String allowed;
        final boolean member;
        final boolean mostSpecialised;

        Island(Matcher m) {
            line = m.group(0);
            ok = "OK".equals(m.group(1));
            shape = m.group(2);
            members = Integer.parseInt(m.group(3));
            compute = m.group(6);
            precision = m.group(7);
            allowed = m.group(8);
            member = "1".equals(m.group(9));
            mostSpecialised = "1".equals(m.group(10));
        }
    }

    private static String report;

    @BeforeAll
    static void sweep() {
        report = Nd4j.getNativeOps().openVinoIslandPrecisionSelfCheckReport();
    }

    private static boolean compiledIn() {
        return !report.startsWith("openvino=absent");
    }

    private static Header header() {
        Matcher m = HEADER.matcher(report);
        assertTrue(m.find(), "the report opens with its header line\n" + report);
        return new Header(m);
    }

    private static List<Island> islands() {
        List<Island> islands = new ArrayList<>();
        Matcher m = ISLAND.matcher(report);
        while (m.find()) islands.add(new Island(m));
        return islands;
    }

    /** The cases and failures of each shape, as the report's ISLAND_PRECISION_SHAPE lines state them. */
    private static Map<String, int[]> tallies() {
        Map<String, int[]> tallies = new HashMap<>();
        Matcher m = SHAPE.matcher(report);
        while (m.find()) {
            int[] previous = tallies.put(m.group(1), new int[] {Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3))});
            assertNull(previous, "one summary line per shape\n" + report);
        }
        return tallies;
    }

    @Test
    void theReportSaysWhetherOpenVinoIsCompiledIn() {
        assertFalse(report.contains("_ERROR"), report);
        if (!compiledIn()) {
            assertEquals(ABSENT, report.trim());
            return;
        }
        header();
    }

    /** No island is compiled under a precision outside a dispatch's set, or under a less specialised one. */
    @Test
    void everyIslandIsCompiledUnderAPrecisionItsDispatchesAllow() {
        if (!compiledIn()) return;
        List<Island> islands = islands();
        assertFalse(islands.isEmpty(), report);
        for (Island island : islands) {
            assertTrue(island.member, "the precision is in every dispatch's set\n" + island.line);
            assertTrue(island.mostSpecialised, "the precision is the most specialised one the sets share\n" + island.line);
            assertTrue(island.ok, island.line);
        }
        assertFalse(FAILED.matcher(report).find(), report);
        Matcher issues = ISSUES.matcher(report);
        assertTrue(issues.find(), report);
        assertEquals("0", issues.group(1), report);
    }

    /**
     * Each island shape is built from the admitted dispatches: the empty island once, the FLOAT32 dispatch alone
     * once, and each BFLOAT16-compute dispatch alone and beside the FLOAT32 one in both orders. A host that
     * computes BFLOAT16 natively admits BFLOAT16-compute dispatches, so every shape has a case there.
     */
    @Test
    void everyIslandShapeHasCasesBuiltFromTheAdmittedDispatches() {
        if (!compiledIn()) return;
        Header header = header();
        Map<String, Integer> lines = new HashMap<>();
        for (Island island : islands()) lines.merge(island.shape, 1, Integer::sum);
        Map<String, int[]> tallies = tallies();
        for (String shape : SHAPES) {
            assertTrue(tallies.containsKey(shape), "a summary line for the shape " + shape + "\n" + report);
            int counted = lines.getOrDefault(shape, 0);
            assertEquals(counted, tallies.get(shape)[0], "the summary counts the shape's lines: " + shape + "\n" + report);
            assertEquals(0, tallies.get(shape)[1], "no case of the shape fails: " + shape + "\n" + report);
        }
        assertEquals(1, tallies.get("empty")[0], report);
        assertNotEquals("none", header.f32Companion, "the lane admits a FLOAT32-compute dispatch\n" + report);
        assertEquals(1, tallies.get("f32-alone")[0], report);
        assertEquals(header.bf16Dispatches, tallies.get("bf16-alone")[0], report);
        assertEquals(header.bf16Dispatches, tallies.get("bf16-then-f32")[0], report);
        assertEquals(header.bf16Dispatches, tallies.get("f32-then-bf16")[0], report);
        assertEquals(header.bf16Dispatches > 0 ? 1 : 0, tallies.get("bf16-all")[0], report);
        if (header.nativeBf16) {
            assertTrue(header.bf16Dispatches > 0,
                    "a host that computes BFLOAT16 natively admits BFLOAT16-compute dispatches\n" + report);
            for (String shape : SHAPES) {
                assertTrue(tallies.get(shape)[0] >= 1, "a case of the shape " + shape + "\n" + report);
            }
        }
    }

    /**
     * A BFLOAT16-compute dispatch can be compiled under bf16 alone in its island and under f32 beside a dispatch
     * that computes another type, where the host computes BFLOAT16 natively; any other dispatch only under f32.
     */
    @Test
    void aDispatchIsAllowedBf16OnlyWhereItComputesBf16AndTheHostDoes() {
        if (!compiledIn()) return;
        boolean nativeBf16 = header().nativeBf16;
        String bf16Set = nativeBf16 ? "bf16,f32" : "f32";
        for (Island island : islands()) {
            switch (island.shape) {
                case "bf16-alone":
                    assertEquals("BFLOAT16", island.compute, island.line);
                    assertEquals(bf16Set, island.allowed,
                            "a BFLOAT16-compute dispatch's set follows the host's ISA\n" + island.line);
                    break;
                case "f32-alone":
                    // DataTypeUtils::asString names FLOAT32 "FLOAT" (DataType.FLOAT).
                    assertEquals("FLOAT", island.compute, island.line);
                    assertEquals("f32", island.allowed, "every other dispatch builds under f32 only\n" + island.line);
                    break;
                case "bf16-then-f32":
                    assertEquals("BFLOAT16+FLOAT", island.compute, island.line);
                    assertEquals(nativeBf16 ? "bf16,f32|f32" : "f32", island.allowed, island.line);
                    break;
                case "f32-then-bf16":
                    assertEquals("FLOAT+BFLOAT16", island.compute, island.line);
                    assertEquals(nativeBf16 ? "f32|bf16,f32" : "f32", island.allowed, island.line);
                    break;
                default:
                    break;
            }
        }
    }

    /**
     * The BFLOAT16-only islands are compiled under bf16 where the host computes it and the islands that hold a
     * dispatch of another type, or no dispatch, under f32.
     */
    @Test
    void anIslandIsCompiledUnderTheMostSpecialisedPrecisionItsDispatchesShare() {
        if (!compiledIn()) return;
        String bf16Island = header().nativeBf16 ? "bf16" : "f32";
        for (Island island : islands()) {
            switch (island.shape) {
                case "empty":
                    assertEquals(0, island.members, island.line);
                    assertEquals("f32", island.precision, "an island with no central dispatch builds under f32\n" + island.line);
                    break;
                case "f32-alone":
                case "bf16-then-f32":
                case "f32-then-bf16":
                    assertEquals("f32", island.precision, island.line);
                    break;
                case "bf16-alone":
                case "bf16-all":
                    assertEquals(bf16Island, island.precision, island.line);
                    break;
                default:
                    fail("an island shape the report does not name\n" + island.line);
            }
        }
    }
}
