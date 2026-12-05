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

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.BuildRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.CatalogRow;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.SampleArgs;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.ScalarRow;
import org.junit.jupiter.api.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * A harness call carries the tArgs native's probe slot carries (buildKernelCoverageProbeSlot, KernelLaneCoverage.cpp):
 * each tArg-read scalar's default at its own tArgIndex, a gap between them 0.0, else the row's sampleTArgs. Native
 * prints that list (COVERAGE_BUILD_PROBE_TARGS) and {@link KernelCatalogConstruction#tArgDefaultsFor} returns it.
 * Before, the harness packed the row's scalars in declared order: a gapped row such as CompareAndSet (compare, eps and
 * mode at tArgs 0, 2 and 3) was called with three tArgs in the wrong slots where every lane's verdict was computed on
 * four.
 */
public class ProbeTArgsWitnessTest {

    /** kernelSpecRowSweepReport appends every row's COVERAGE_BUILD* lines, so one cheap row carries them all. */
    private static final String BUILD_LINES_ROW = "gather";

    /** The rows that declare tArgs 0, 2 and 3 and leave tArg 1 unread (ops.h's {compare, _, eps, mode}). */
    private static final List<String> GAPPED_ROWS = Arrays.asList("scalar/CompareAndSet", "pairwise/CompareAndSet");

    private static String buildLines() {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(BUILD_LINES_ROW);
        assertNotNull(report, "kernelSpecRowSweepReport returned no report");
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "kernelSpecRowSweepReport failed: " + report.trim());
        return report;
    }

    /** The tArgs the harness built before: the row's scalars in declared order, else its sampleTArgs. */
    private static double[] declaredOrder(List<ScalarRow> scalars, SampleArgs sample) {
        if (scalars.isEmpty()) return sample.tArgs.clone();
        double[] values = new double[scalars.size()];
        for (int i = 0; i < values.length; i++) values[i] = scalars.get(i).defaultValue;
        return values;
    }

    /** A gapped row's call carries native's slot: four tArgs, the unread tArg 1 held at 0.0. */
    @Test
    public void gappedRowCallsCarryTheNativeSlotTArgs() {
        String report = buildLines();
        Map<String, BuildRow> builds = KernelCatalogConstruction.parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = KernelCatalogConstruction.parseBuildScalars(report);
        Map<String, SampleArgs> samples = KernelCatalogConstruction.parseSampleArgs(report);
        for (String row : GAPPED_ROWS) {
            BuildRow build = builds.get(row);
            assertNotNull(build, "the build lines have no COVERAGE_BUILD row " + row);
            SampleArgs sample = samples.get(row);
            assertNotNull(sample, row + " has no COVERAGE_BUILD_PROBE_TARGS line");
            List<ScalarRow> rowScalars = scalars.getOrDefault(row, Collections.emptyList());
            assertEquals(3, rowScalars.size(), row + " declares compare, eps and mode");
            assertEquals(4, sample.probeTArgs.length, row + ": native's probe slot holds tArgs 0..3");
            assertEquals(0.0, sample.probeTArgs[1], row + ": tArg 1 is declared by no scalar");
            CatalogRow call = new CatalogRow(null, DataType.FLOAT, build, rowScalars, Collections.emptyList(),
                    Collections.emptyList(), null, Collections.emptyList(), null, sample);
            assertArrayEquals(sample.probeTArgs, KernelCatalogConstruction.tArgDefaultsFor(call),
                    row + ": the harness call's tArgs are native's probe slot's");
            assertEquals(3, declaredOrder(rowScalars, sample).length,
                    row + ": the declared-order call this replaces held three tArgs");
        }
    }

    /**
     * Every row's call is native's probe slot, and the rows whose harness call this changes are measured: each one
     * whose declared-order tArgs differ from its probe slot's is printed as {@code PROBE_TARGS_DELTA <row>
     * declared=[...] probe=[...]}, so the harness-side delta of this fix is read from the run, not estimated. The gapped
     * rows are among them.
     */
    @Test
    public void everyRowCallIsItsProbeSlotAndTheDeltaIsMeasured() {
        String report = buildLines();
        Map<String, BuildRow> builds = KernelCatalogConstruction.parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = KernelCatalogConstruction.parseBuildScalars(report);
        Map<String, SampleArgs> samples = KernelCatalogConstruction.parseSampleArgs(report);
        Map<String, String> delta = new TreeMap<>();
        for (Map.Entry<String, BuildRow> entry : builds.entrySet()) {
            String row = entry.getKey();
            SampleArgs sample = samples.getOrDefault(row, SampleArgs.NONE);
            List<ScalarRow> rowScalars = scalars.getOrDefault(row, Collections.emptyList());
            CatalogRow call = new CatalogRow(null, DataType.FLOAT, entry.getValue(), rowScalars, Collections.emptyList(),
                    Collections.emptyList(), null, Collections.emptyList(), null, sample);
            assertArrayEquals(sample.probeTArgs, KernelCatalogConstruction.tArgDefaultsFor(call),
                    row + ": the harness call's tArgs are native's probe slot's");
            double[] declared = declaredOrder(rowScalars, sample);
            if (!Arrays.equals(declared, sample.probeTArgs))
                delta.put(row, "declared=" + Arrays.toString(declared) + " probe=" + Arrays.toString(sample.probeTArgs));
        }
        for (Map.Entry<String, String> entry : delta.entrySet())
            System.out.println("PROBE_TARGS_DELTA " + entry.getKey() + " " + entry.getValue());
        System.out.println("PROBE_TARGS_DELTA_ROWS " + delta.size() + " of " + builds.size());
        for (String row : GAPPED_ROWS)
            assertTrue(delta.containsKey(row), row + " must be among the rows whose harness call changes");
    }
}
