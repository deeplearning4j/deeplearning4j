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

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The plan-level self-check of random_shuffle's streamed stages (libnd4j ProgramPrimitives.cpp
 * permutationStageSpaceReport, read through {@code NativeOps#kernelSpecProgramPlanSelfCheckReport}).
 *
 * <p>A streamed lane runs the permutation as the stages of RandomStageHooks.h randomPermutationStages: an iota over the
 * rows, the chunk / merge / tail passes over the units of each level, a snapshot of the input and the gather of its
 * rows. Every stage presents one position per row, unit or element, and declares each of its values in the space it
 * presents (randomPermutationStageSpace). A lane that holds a declared shape as a tensor (Triton) holds such a value
 * one per presented position only when KernelTemplates.h heldPerPosition says so; a value of any other shape is a tile
 * of that shape beside the stage's position index, and the first arithmetic that mixes the two is refused ("index
 * operands of incompatible shapes: [64] vs [2, 3]"). The lanes that keep a shape as bookkeeping on per-invocation
 * scalars accept either declaration, so no SIMT lane's parity test sees the difference.
 *
 * <p>The report states, for several output shapes and with no lane or device, that every stage holds its values one per
 * position. It is not evidence of any lane's execution; the lane-level proofs are KernelSpecLaneRowParityTest
 * ({@code -Dtest.cases.match="^TRITON/random_shuffle/"}) and RandomFamilyRawBitParityTest.
 */
@Tag("dsp")
public class PermutationStageSpaceSelfCheckTest {
    private static final Pattern SPACES = Pattern.compile(
            "^PERMUTATION_STAGE_SPACES shape=\\[([0-9,]*)\\] rows=(\\d+) power=(\\d+) stages=(\\d+) perPosition=(\\d+)"
                    + " phases=([A-Z,]*)$", Pattern.MULTILINE);

    private static String report;

    /** One PERMUTATION_STAGE_SPACES line. */
    private static final class Shape {
        final String extents;
        final long rows;
        final int power;
        final int stages;
        final int perPosition;
        final String phases;

        Shape(Matcher m) {
            extents = m.group(1);
            rows = Long.parseLong(m.group(2));
            power = Integer.parseInt(m.group(3));
            stages = Integer.parseInt(m.group(4));
            perPosition = Integer.parseInt(m.group(5));
            phases = m.group(6);
        }
    }

    @BeforeAll
    static void computeReport() {
        report = Nd4j.getNativeOps().kernelSpecProgramPlanSelfCheckReport();
        assertFalse(report.contains("_ERROR"), report);
    }

    private static List<Shape> shapes() {
        List<Shape> shapes = new ArrayList<>();
        Matcher m = SPACES.matcher(report);
        while (m.find()) shapes.add(new Shape(m));
        return shapes;
    }

    private static Shape shapeOf(String extents) {
        for (Shape shape : shapes()) {
            if (shape.extents.equals(extents)) return shape;
        }
        throw new AssertionError("no PERMUTATION_STAGE_SPACES line for shape [" + extents + "]\n" + report);
    }

    @Test
    void everyStageOfEveryShapeHoldsItsValuesOnePerPosition() {
        List<Shape> shapes = shapes();
        assertEquals(7, shapes.size(), "one PERMUTATION_STAGE_SPACES line per output shape\n" + report);
        for (Shape shape : shapes) {
            String line = "shape [" + shape.extents + "] phases " + shape.phases + "\n" + report;
            assertTrue(shape.stages > 0, "a shape with elements has stages\n" + line);
            assertEquals(shape.stages, shape.perPosition,
                    "every stage holds its values one per position in the space it declares them in\n" + line);
        }
        assertTrue(report.contains("PERMUTATION_STAGE_SPACES_ISSUES count=0"), report);
    }

    @Test
    void theCensusProbeShapeRunsIotaChunkSnapshotAndGatherWithOneUnitInTheChunkStage() {
        // The KernelSpec gate probes random_shuffle at [2, 3]: two rows are one chunk (power 0), so stage 1 is the
        // chunk stage whose positions are its one unit. Declared in the output's [2, 3] it would be a tile beside
        // that one position, which Triton refuses.
        Shape probe = shapeOf("2,3");
        assertEquals(2, probe.rows, report);
        assertEquals(0, probe.power, report);
        assertEquals(4, probe.stages, report);
        assertEquals("IOTA,CHUNK,SNAPSHOT,GATHER", probe.phases, report);
        assertEquals(probe.stages, probe.perPosition, report);
    }

    @Test
    void theStagesOfAnyOutputRankAreHeldOnePerPosition() {
        for (String extents : new String[] {"64,3", "7", "3,4,5"}) {
            Shape shape = shapeOf(extents);
            assertEquals(0, shape.power, "a single chunk\n" + report);
            assertEquals("IOTA,CHUNK,SNAPSHOT,GATHER", shape.phases, extents + "\n" + report);
            assertEquals(shape.stages, shape.perPosition, extents + "\n" + report);
        }
    }

    @Test
    void mergeLevelsAndTheCopiesOfFewerThanTwoRowsAreHeldOnePerPosition() {
        Shape merged = shapeOf("8388611,2");
        assertTrue(merged.power >= 2, "two merge levels, several units at the lower one\n" + report);
        assertTrue(merged.phases.startsWith("IOTA,CHUNK,"), merged.phases);
        assertTrue(merged.phases.contains(",MERGE,") && merged.phases.contains(",TAIL,"), merged.phases);
        assertTrue(merged.phases.endsWith(",SNAPSHOT,GATHER"), merged.phases);
        assertEquals(merged.stages, merged.perPosition, report);
        for (String extents : new String[] {"1,3", ""}) {
            Shape copy = shapeOf(extents);
            assertEquals(1, copy.rows, report);
            assertEquals("COPY", copy.phases, "fewer than two rows are the one copy stage\n" + report);
            assertEquals(copy.stages, copy.perPosition, report);
        }
    }
}
