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

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The plan-level self-check of the KernelSpec programs (libnd4j ProgramPrimitives.h
 * formatProgramPlanSelfCheckReport, read through {@code NativeOps#kernelSpecProgramPlanSelfCheckReport}).
 *
 * <p>It states two facts about plans, not about a device:
 * <ul>
 *   <li>two programs that differ only in a node's computeCastConst or positionCarrierConst are different
 *       programs for the comparison that decides whether a lane condition changes a source list;</li>
 *   <li>the random_shuffle program of more rows than a trace extent holds is cut into slices that each fit the
 *       extent, and the slices composed (run over host memory, the merge state round-tripped between them)
 *       equal the one-stage permutation native runs, element by element. The extents are the one MLX's
 *       provider declares (TensorizedCarriedRegion.h kTensorizedUnrolledRounds), the unbounded one of a lane
 *       whose loop is a device loop (StableHLO, OpenVINO) and the streamed stage's.</li>
 * </ul>
 * It is not evidence of MLX, StableHLO or OpenVINO execution or throughput.
 */
@Tag("dsp")
public class ProgramPlanSelfCheckTest {
    /** The trace extent MLX's provider declares: libnd4j TensorizedCarriedRegion.h kTensorizedUnrolledRounds. */
    private static final long MLX_EXTENT = 256;
    /** The streamed stage's: libnd4j PermutationTemplates.h PermutationPlan::kSliceRounds. */
    private static final long STREAMED_EXTENT = 1L << 19;

    private static final Pattern SLICES = Pattern.compile(
            "^PERMUTATION_SLICES rows=(\\d+) power=(\\d+) extent=(\\w+) source=(.+?) slices=(\\d+) longest=(\\d+)"
                    + " fits=([01]) permutation=([01]) composed=([01])$", Pattern.MULTILINE);

    /** One PERMUTATION_SLICES line. */
    private static final class Row {
        final long rows;
        final int power;
        final String extent;
        final String source;
        final long slices;
        final long longest;
        final boolean fits;
        final boolean permutation;
        final boolean composed;

        Row(Matcher m) {
            rows = Long.parseLong(m.group(1));
            power = Integer.parseInt(m.group(2));
            extent = m.group(3);
            source = m.group(4);
            slices = Long.parseLong(m.group(5));
            longest = Long.parseLong(m.group(6));
            fits = "1".equals(m.group(7));
            permutation = "1".equals(m.group(8));
            composed = "1".equals(m.group(9));
        }
    }

    private static String report() {
        String report = Nd4j.getNativeOps().kernelSpecProgramPlanSelfCheckReport();
        assertFalse(report.contains("_ERROR"), report);
        return report;
    }

    private static List<Row> rows(String report, String sourcePrefix) {
        List<Row> rows = new ArrayList<>();
        Matcher m = SLICES.matcher(report);
        while (m.find()) {
            Row row = new Row(m);
            if (row.source.startsWith(sourcePrefix)) rows.add(row);
        }
        return rows;
    }

    @Test
    void programsThatDifferOnlyInANodePolicyAreDistinct() {
        String report = report();
        assertTrue(report.contains("PROGRAM_DISTINCT identical=1 computeCastConst=1 positionCarrierConst=1 bothPolicies=1"),
                report);
        assertTrue(report.contains("PROGRAM_DISTINCT_ISSUES count=0"), report);
    }

    @Test
    void everySliceFitsMlxExtentAndComposedSlicesEqualTheOneStagePermutation() {
        String report = report();
        List<Row> mlx = rows(report, "MLX provider");
        assertEquals(2, mlx.size(), "one MLX line per permutation size\n" + report);
        boolean oneChunk = false;
        boolean mergeLevels = false;
        for (Row row : mlx) {
            String line = row.rows + " rows at extent " + row.extent + "\n" + report;
            assertEquals(String.valueOf(MLX_EXTENT), row.extent, line);
            assertTrue(row.rows > MLX_EXTENT, "more rows than the extent holds rounds\n" + line);
            assertTrue(row.slices > 1, "more rounds than one slice holds\n" + line);
            assertTrue(row.longest <= MLX_EXTENT, "every slice fits the extent\n" + line);
            assertTrue(row.fits, line);
            assertTrue(row.permutation, "the one-stage result is a permutation of the rows\n" + line);
            assertTrue(row.composed, "composed slices equal the one-stage permutation\n" + line);
            oneChunk |= row.power == 0;
            mergeLevels |= row.power >= 2;
        }
        assertTrue(oneChunk, "a permutation of a single chunk\n" + report);
        assertTrue(mergeLevels, "a permutation with merge levels of more than one unit\n" + report);
        assertTrue(report.contains("PERMUTATION_SLICES_ISSUES count=0"), report);
    }

    @Test
    void aLoopOfAnyLengthIsOneSliceWhereTheLaneHoldsADeviceLoop() {
        String report = report();
        List<Row> unbounded = rows(report, "StableHLO and OpenVINO providers");
        assertEquals(2, unbounded.size(), report);
        for (Row row : unbounded) {
            String line = row.rows + " rows at the unbounded extent\n" + report;
            assertEquals("unbounded", row.extent, line);
            // The chunk loop, then a merge and a tail loop per level: one slice each, whatever the rows.
            assertEquals(1 + 2L * row.power, row.slices, line);
            assertTrue(row.fits && row.permutation && row.composed, line);
        }
    }

    @Test
    void theStreamedStageSlicesNoMoreThanItsExtent() {
        String report = report();
        List<Row> streamed = rows(report, "streamed stage");
        assertFalse(streamed.isEmpty(), report);
        for (Row row : streamed) {
            String line = row.rows + " rows at the streamed extent\n" + report;
            assertEquals(String.valueOf(STREAMED_EXTENT), row.extent, line);
            assertTrue(row.longest <= STREAMED_EXTENT, line);
            assertTrue(row.fits && row.permutation && row.composed, line);
        }
    }

    @Test
    void aPermutationPastTheRowLimitIsAnErrorOnEveryBackend() {
        String report = report();
        // PermutationPlan is the one plan the native helpers and every compiled lane build: the largest supported
        // row count builds, and one more row THROWs naming the limit rather than computing wrapped offsets.
        assertTrue(report.contains("PERMUTATION_ROW_LIMIT limit=1099511627776 largestPower=18 largestBuilds=1"
                + " beyondThrows=1"), report);
        assertTrue(report.contains("rows are supported"), report);
        assertTrue(report.contains("PERMUTATION_SLICES_ISSUES count=0"), report);
    }
}
