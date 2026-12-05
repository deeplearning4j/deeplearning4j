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

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.factory.Nd4j;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The KernelSpec coverage census dry-runs every lane's admission and emission for a row at every dtype
 * (KernelSpecCensusProbeScope, CensusProbeScope.h). Those probes are not a plan compile: their DSP_DIAG events must
 * never enter the plan-execution ring a test reads. A lazily built census asked after {@link DspDiagnostics#clear()}
 * used to fill that ring with every engine's "GEMM admitted" and "generated from KernelSpec" lines, which failed
 * engine-agnostic ring checks and could satisfy a lane's own generation check without the plan having generated
 * anything. The ring withholds them now and the report counts them under {@code censusProbeEventsWithheld}.
 *
 * <p>The census cells are memoized per process, so the probing branch is proven in a JVM of its own
 * ({@code -Dtest=CensusProbeRingIsolationTest}); in a shared fork an earlier report may leave nothing to probe, and
 * the ring must hold no COMPILE event either way.
 */
class CensusProbeRingIsolationTest {

    /** Rows every artifact registers and every compiled lane probes. */
    private static final String[] ROWS = {"transform_same/Neg", "transform_same/Square", "transform_same/Abs"};

    @Test
    void censusProbesNeverRecordIntoThePlanExecutionRing() {
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.clear();
            for (String row : ROWS) {
                String census = Nd4j.getNativeOps().kernelSpecRowCoverageCensusReport(row);
                assertFalse(census == null || census.startsWith("{\"coverage\":[],\"error\":"),
                        row + ": the row census failed: " + census);
            }
            String report = DspDiagnostics.getJsonReport();
            assertTrue(report.contains("\"censusProbeEventsWithheld\""),
                    "the report does not account for withheld census probe events: " + report);
            assertFalse(report.contains("\"COMPILE\": { \"events\""),
                    "census probes recorded COMPILE events into the plan-execution ring: " + report);
            assertFalse(report.contains("\"category\": \"COMPILE\""),
                    "census probes recorded COMPILE events into the plan-execution ring: " + report);
        }
    }
}
